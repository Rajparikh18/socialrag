import type { BackendState } from '../hooks/useBackendState';
import type { DatasetStats, Health } from '../lib/types';

export const healthFixture: Health = {
  status: 'ok', post_count: 12, model: 'openai/gpt-oss-120b',
  relevance_threshold: 0.35, max_question_length: 2000, max_tool_steps: 10,
  qdrant: { status: 'connected', mode: 'local', collection: 'social' },
};

export const statsFixture: DatasetStats = {
  total_posts: 12, total_comments: 34,
  date_range: { start: '2024-01-02', end: '2024-06-03' },
  top_hashtags: [{ tag: 'jaipur', count: 4 }, { tag: 'books', count: 2 }],
  suggested_questions: [{ capability: 'Semantic Search', question: 'What are people saying about Jaipur?' }],
};

export const backendFixture: BackendState = {
  connection: 'connected', health: healthFixture, stats: statsFixture,
  refreshing: false, healthError: null, statsError: null,
  statsStale: false, lastChecked: 1,
};

export function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => { resolve = resolvePromise; reject = rejectPromise; });
  return { promise, resolve, reject };
}
