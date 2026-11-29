export interface Health {
  status: 'ok' | 'degraded';
  post_count: number;
  model: string;
  relevance_threshold: number;
  max_question_length: number;
  max_tool_steps: number;
  qdrant: {
    status: 'connected' | 'unavailable';
    mode: 'cloud' | 'local';
    collection: string;
  };
}

export interface DatasetStats {
  total_posts: number;
  total_comments: number;
  date_range: { start: string | null; end: string | null };
  top_hashtags: { tag: string; count: number }[];
  suggested_questions: { capability: string; question: string }[];
}

export interface ChatResponse {
  answer: string;
  latency_ms: number;
  status: 'success';
}

export type ApiErrorKind = 'network' | 'timeout' | 'service' | 'validation' | 'protocol';
export type AnswerKind = 'dataset' | 'abstention' | 'result-limit' | 'step-limit';

export interface UserEntry {
  id: string;
  role: 'user';
  content: string;
}

export interface AssistantEntry {
  id: string;
  role: 'assistant';
  content: string;
  latencyMs: number | null;
  answerKind: AnswerKind | 'error';
  errorKind?: ApiErrorKind;
}

export type ChatEntry = UserEntry | AssistantEntry;
