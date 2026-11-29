import { describe, expect, it } from 'vitest';
import { ABSTENTION_ANSWER, RESULT_LIMIT_ANSWER, STEP_LIMIT_ANSWER, classifyAnswer, formatDateRange, questionLength, safeMarkdownUrl } from './format';

describe('dataset answer classification', () => {
  it.each([
    [ABSTENTION_ANSWER, 'abstention'], [RESULT_LIMIT_ANSWER, 'result-limit'],
    [STEP_LIMIT_ANSWER, 'step-limit'], ['The highest-liked post has 123 likes.', 'dataset'],
  ])('classifies the exact answer without altering it', (answer, kind) => {
    expect(classifyAnswer(answer)).toBe(kind);
  });

  it('does not mistake a quoted guardrail inside a real answer for abstention', () => {
    expect(classifyAnswer(`The comment says: ${ABSTENTION_ANSWER}`)).toBe('dataset');
  });
});

describe('Unicode question length', () => {
  it('matches Python code-point counting for astral characters', () => {
    expect(questionLength('a\u{1F600}\u{10437}')).toBe(3);
    expect(questionLength('\u{1F469}\u200D\u{1F4BB}')).toBe(3);
    expect(questionLength('e\u0301')).toBe(2);
  });
});

describe('safe presentation', () => {
  it.each(['javascript:alert(1)', 'data:text/html,test', '//unsafe.example', '/relative', ' javascript:alert(1)'])('rejects unsafe or non-external links: %s', (url) => {
    expect(safeMarkdownUrl(url)).toBeUndefined();
  });
  it('allows HTTPS and mail links', () => {
    expect(safeMarkdownUrl('https://example.com/post')).toBe('https://example.com/post');
    expect(safeMarkdownUrl('mailto:research@example.com')).toBe('mailto:research@example.com');
  });
  it('handles missing dates without inventing a range', () => {
    expect(formatDateRange({ start: null, end: null })).toBe('No dates available');
    expect(formatDateRange({ start: '2024-01-02', end: '2024-01-02' })).toBe('Jan 2, 2024');
  });
});
