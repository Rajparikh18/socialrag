import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, CHAT_TIMEOUT_MS, askQuestion, getDatasetStats, getHealth, normalizeApiBase } from './api';
import { healthFixture, statsFixture } from '../test/fixtures';

const fetchMock = vi.fn<typeof fetch>();
const signal = () => new AbortController().signal;
const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

beforeEach(() => { fetchMock.mockReset(); vi.stubGlobal('fetch', fetchMock); });
afterEach(() => { vi.useRealTimers(); });

describe('API requests', () => {
  it('defaults to localhost and removes all trailing slashes', () => {
    expect(normalizeApiBase()).toBe('http://localhost:8000');
    expect(normalizeApiBase(' https://api.example.com/// ')).toBe('https://api.example.com');
  });

  it('sends only the stateless question and max_steps and preserves the answer', async () => {
    const answer = '  **Original** answer.\n\nSecond paragraph.  ';
    fetchMock.mockResolvedValue(response({ answer, latency_ms: 931, status: 'success' }));
    expect(await askQuestion('Which post has the highest likes?', signal())).toEqual({ answer, latency_ms: 931, status: 'success' });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('http://localhost:8000/api/chat');
    expect(init?.method).toBe('POST');
    expect(JSON.parse(init?.body as string)).toEqual({ question: 'Which post has the highest likes?', max_steps: 5 });
    expect(init?.credentials).toBe('omit');
    expect(init?.signal).toBeInstanceOf(AbortSignal);
  });

  it('retains a degraded health body but also retains the non-2xx HTTP state', async () => {
    fetchMock.mockResolvedValue(response(healthFixture, 503));
    expect(await getHealth(signal())).toEqual({ health: healthFixture, httpOk: false, httpStatus: 503 });
  });

  it('gets statistics without adding JSON content headers to a GET', async () => {
    fetchMock.mockResolvedValue(response(statsFixture));
    expect(await getDatasetStats(signal())).toEqual(statsFixture);
    expect(fetchMock.mock.calls[0][0]).toBe('http://localhost:8000/api/dataset/stats');
    expect(fetchMock.mock.calls[0][1]?.headers).toEqual({ Accept: 'application/json' });
  });
});

describe('API failures', () => {
  it('uses a service error answer verbatim and retains server latency', async () => {
    fetchMock.mockResolvedValue(response({ answer: 'Provider unavailable. Please try again.', latency_ms: 54, status: 'error' }, 503));
    await expect(askQuestion('Question', signal())).rejects.toMatchObject({ kind: 'service', message: 'Provider unavailable. Please try again.', latencyMs: 54, httpStatus: 503 });
  });

  it('parses validation detail instead of treating it as a dataset answer', async () => {
    fetchMock.mockResolvedValue(response({ detail: 'Question is too long.' }, 422));
    await expect(askQuestion('Question', signal())).rejects.toMatchObject({ kind: 'validation', message: 'Question is too long.', latencyMs: null });
  });

  it('handles standard structured validation details', async () => {
    fetchMock.mockResolvedValue(response({ detail: [{ loc: ['body', 'question'], msg: 'Input should be a valid string' }] }, 422));
    await expect(askQuestion('Question', signal())).rejects.toMatchObject({ kind: 'validation', message: 'Input should be a valid string' });
  });

  it('surfaces an offline network failure distinctly', async () => {
    fetchMock.mockRejectedValue(new TypeError('Failed to fetch'));
    await expect(askQuestion('Question', signal())).rejects.toMatchObject({ kind: 'network', latencyMs: null, message: expect.stringContaining('Cannot reach the API') });
  });

  it('handles a non-JSON gateway failure', async () => {
    fetchMock.mockResolvedValue(new Response('<html>Bad gateway</html>', { status: 502 }));
    await expect(askQuestion('Question', signal())).rejects.toMatchObject({ kind: 'service', message: 'The API returned HTTP 502. Please try again.' });
  });

  it('never accepts an error body as a successful dataset answer, even on HTTP 200', async () => {
    fetchMock.mockResolvedValue(response({ answer: 'Service failed.', status: 'error', latency_ms: 10 }));
    await expect(askQuestion('Question', signal())).rejects.toMatchObject({ kind: 'service', message: 'Service failed.' });
  });

  it('rejects malformed successful responses', async () => {
    fetchMock.mockResolvedValue(response({ answer: 'No latency or status.' }));
    await expect(askQuestion('Question', signal())).rejects.toBeInstanceOf(ApiError);
    fetchMock.mockResolvedValue(response({ total_posts: 'invented' }));
    await expect(getDatasetStats(signal())).rejects.toMatchObject({ kind: 'protocol' });
  });

  it('times out a stalled request and cleans up its timer', async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation((_input, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
    }));
    const pending = askQuestion('Question', signal());
    const assertion = expect(pending).rejects.toMatchObject({ kind: 'timeout', latencyMs: null });
    await vi.advanceTimersByTimeAsync(CHAT_TIMEOUT_MS);
    await assertion;
    expect(vi.getTimerCount()).toBe(0);
  });

  it('propagates intentional cancellation without converting it into an offline error', async () => {
    fetchMock.mockImplementation((_input, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
    }));
    const controller = new AbortController();
    const pending = askQuestion('Question', controller.signal);
    const assertion = expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    controller.abort();
    await assertion;
  });
});
