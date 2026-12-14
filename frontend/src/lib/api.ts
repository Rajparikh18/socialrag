import type { ApiErrorKind, ChatResponse, DatasetStats, Health } from './types';

export function normalizeApiBase(value?: string): string {
  return (value?.trim() || 'http://localhost:8000').replace(/\/+$/, '');
}

export const API_BASE = normalizeApiBase(import.meta.env.VITE_API_BASE_URL);
export const READ_TIMEOUT_MS = 60_000;
export const CHAT_TIMEOUT_MS = 180_000;

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly latencyMs: number | null;
  readonly httpStatus?: number;

  constructor(kind: ApiErrorKind, message: string, latencyMs: number | null = null, httpStatus?: number) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind;
    this.latencyMs = latencyMs;
    this.httpStatus = httpStatus;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function latency(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

function detailMessage(detail: unknown): string | undefined {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const messages = detail.flatMap((item: unknown) => isRecord(item) && typeof item.msg === 'string' ? [item.msg] : []);
    if (messages.length) return messages.join(' ');
  }
  return undefined;
}

function responseError(status: number, body: unknown): ApiError {
  const payload = isRecord(body) ? body : {};
  const message = typeof payload.answer === 'string'
    ? payload.answer
    : detailMessage(payload.detail) ?? `The API returned HTTP ${status}. Please try again.`;
  return new ApiError(status === 422 ? 'validation' : 'service', message, latency(payload.latency_ms), status);
}

async function requestJson(path: string, signal: AbortSignal, timeoutMs: number, init: RequestInit = {}) {
  const controller = new AbortController();
  let timedOut = false;
  const abort = () => controller.abort();
  if (signal.aborted) throw new DOMException('Request aborted', 'AbortError');
  signal.addEventListener('abort', abort, { once: true });
  const timeout = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { Accept: 'application/json', ...init.headers },
      credentials: 'omit',
      cache: 'no-store',
      signal: controller.signal,
    });
    let body: unknown;
    try {
      body = await response.json();
    } catch {
      if (signal.aborted) throw new DOMException('Request aborted', 'AbortError');
      if (timedOut) throw new ApiError('timeout', 'The API took too long to respond. It may be waking up; please try again.');
      if (response.ok) throw new ApiError('protocol', 'The API returned an unexpected response. Please try again.');
      body = null;
    }
    return { body, ok: response.ok, status: response.status };
  } catch (error) {
    if (signal.aborted) throw new DOMException('Request aborted', 'AbortError');
    if (timedOut) throw new ApiError('timeout', 'The API took too long to respond. It may be waking up; please try again.');
    if (error instanceof ApiError) throw error;
    throw new ApiError('network', 'Cannot reach the API. Check your connection and API address, then reconnect.');
  } finally {
    window.clearTimeout(timeout);
    signal.removeEventListener('abort', abort);
  }
}

function isHealth(value: unknown): value is Health {
  if (!isRecord(value) || !isRecord(value.qdrant)) return false;
  return (value.status === 'ok' || value.status === 'degraded')
    && isCount(value.post_count)
    && typeof value.model === 'string'
    && typeof value.relevance_threshold === 'number' && Number.isFinite(value.relevance_threshold)
    && isCount(value.max_question_length) && value.max_question_length > 0
    && isCount(value.max_tool_steps) && value.max_tool_steps > 0
    && (value.qdrant.status === 'connected' || value.qdrant.status === 'unavailable')
    && (value.qdrant.mode === 'cloud' || value.qdrant.mode === 'local')
    && typeof value.qdrant.collection === 'string';
}

export async function getHealth(signal: AbortSignal) {
  const response = await requestJson('/health', signal, READ_TIMEOUT_MS);
  // A degraded health body is useful even when the endpoint correctly returns 503.
  if (isHealth(response.body)) return { health: response.body, httpOk: response.ok, httpStatus: response.status };
  if (!response.ok) throw responseError(response.status, response.body);
  throw new ApiError('protocol', 'The API returned an invalid health response.');
}

function isStats(value: unknown): value is DatasetStats {
  if (!isRecord(value) || !isRecord(value.date_range)) return false;
  const isDate = (date: unknown) => date === null || (typeof date === 'string'
    && /^\d{4}-\d{2}-\d{2}$/.test(date) && Number.isFinite(Date.parse(`${date}T00:00:00Z`))
    && new Date(`${date}T00:00:00Z`).toISOString().slice(0, 10) === date);
  return isCount(value.total_posts) && isCount(value.total_comments)
    && isDate(value.date_range.start) && isDate(value.date_range.end)
    && Array.isArray(value.top_hashtags)
    && value.top_hashtags.every((item: unknown) => isRecord(item) && typeof item.tag === 'string' && isCount(item.count))
    && Array.isArray(value.suggested_questions)
    && value.suggested_questions.every((item: unknown) => isRecord(item)
      && typeof item.capability === 'string' && typeof item.question === 'string');
}

export async function getDatasetStats(signal: AbortSignal): Promise<DatasetStats> {
  const response = await requestJson('/api/dataset/stats', signal, READ_TIMEOUT_MS);
  if (!response.ok) throw responseError(response.status, response.body);
  if (!isStats(response.body)) throw new ApiError('protocol', 'The API returned invalid dataset statistics.');
  return response.body;
}

export async function askQuestion(question: string, signal: AbortSignal): Promise<ChatResponse> {
  const response = await requestJson('/api/chat', signal, CHAT_TIMEOUT_MS, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, max_steps: 5 }),
  });
  if (!response.ok) throw responseError(response.status, response.body);
  const body = response.body;
  if (isRecord(body) && body.status === 'error') throw responseError(response.status, body);
  if (!isRecord(body) || body.status !== 'success' || typeof body.answer !== 'string' || latency(body.latency_ms) === null) {
    throw new ApiError('protocol', 'The API returned an unexpected chat response. Please try again.');
  }
  return { answer: body.answer, latency_ms: body.latency_ms as number, status: 'success' };
}
