import type { AnswerKind, DatasetStats } from './types';

export const DEFAULT_MAX_QUESTION_LENGTH = 2000;
export const ABSTENTION_ANSWER = "I couldn't find sufficiently relevant content in the social-media dataset to answer that. Please ask about a post or comment from the dataset.";
export const RESULT_LIMIT_ANSWER = 'The request reached its dataset result limit. Please narrow the question and try again.';
export const STEP_LIMIT_ANSWER = 'Stopped: too many tool steps.';

// Python len() counts Unicode code points, not UTF-16 code units or graphemes.
export function questionLength(value: string): number {
  return Array.from(value).length;
}

export function classifyAnswer(answer: string): AnswerKind {
  if (answer === ABSTENTION_ANSWER) return 'abstention';
  if (answer === RESULT_LIMIT_ANSWER) return 'result-limit';
  if (answer === STEP_LIMIT_ANSWER) return 'step-limit';
  return 'dataset';
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat('en-US').format(value);
}

export function formatDateRange(range: DatasetStats['date_range']): string {
  const date = (value: string) => new Intl.DateTimeFormat('en-US', {
    month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
  }).format(new Date(`${value}T00:00:00Z`));

  if (!range.start && !range.end) return 'No dates available';
  if (!range.start) return `Through ${date(range.end!)}`;
  if (!range.end) return `From ${date(range.start)}`;
  if (range.start === range.end) return date(range.start);
  return `${date(range.start)} to ${date(range.end)}`;
}

export function safeMarkdownUrl(url: string): string | undefined {
  return /^(https?:\/\/|mailto:)/i.test(url) ? url : undefined;
}
