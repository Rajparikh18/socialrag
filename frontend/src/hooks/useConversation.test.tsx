import { StrictMode, type ReactNode } from 'react';
import { act, renderHook } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, askQuestion } from '../lib/api';
import { ABSTENTION_ANSWER } from '../lib/format';
import type { ChatResponse } from '../lib/types';
import { deferred } from '../test/fixtures';
import { useConversation } from './useConversation';

vi.mock('../lib/api', async (importOriginal) => ({ ...await importOriginal<typeof import('../lib/api')>(), askQuestion: vi.fn() }));
const askMock = vi.mocked(askQuestion);
const answer: ChatResponse = { answer: 'A dataset answer.', latency_ms: 128, status: 'success' };
beforeEach(() => { askMock.mockReset(); });

describe('stateless chat lifecycle', () => {
  it('prevents immediate duplicate requests, including under StrictMode', async () => {
    const pending = deferred<ChatResponse>();
    askMock.mockReturnValue(pending.promise);
    const { result } = renderHook(() => useConversation(2000), { wrapper: ({ children }: { children: ReactNode }) => <StrictMode>{children}</StrictMode> });
    act(() => {
      expect(result.current.submit('First question')).toBe(true);
      expect(result.current.submit('Duplicate question')).toBe(false);
    });
    expect(askMock).toHaveBeenCalledTimes(1);
    expect(result.current.busy).toBe(true);
    await act(async () => { pending.resolve(answer); await pending.promise; });
    expect(result.current.messages).toHaveLength(2);
    expect(result.current.busy).toBe(false);
    expect(result.current.messages[1]).toMatchObject({ role: 'assistant', answerKind: 'dataset', latencyMs: 128 });
  });

  it('aborts and discards a stale response after Clear Chat even if fetch ignores abort', async () => {
    const pending = deferred<ChatResponse>();
    askMock.mockReturnValue(pending.promise);
    const { result } = renderHook(() => useConversation(2000));
    act(() => { result.current.submit('Question'); });
    const requestSignal = askMock.mock.calls[0][1];
    act(() => { result.current.clear(); });
    expect(requestSignal.aborted).toBe(true);
    await act(async () => { pending.resolve(answer); await pending.promise; });
    expect(result.current.messages).toEqual([]);
    expect(result.current.busy).toBe(false);
    expect(result.current.announcement).toContain('discarded');
  });

  it('cannot let an old request clear the busy state or overwrite a newer chat', async () => {
    const oldRequest = deferred<ChatResponse>();
    const newRequest = deferred<ChatResponse>();
    askMock.mockReturnValueOnce(oldRequest.promise).mockReturnValueOnce(newRequest.promise);
    const { result } = renderHook(() => useConversation(2000));
    act(() => { result.current.submit('Old question'); });
    act(() => { result.current.clear(); result.current.submit('New question'); });
    await act(async () => { oldRequest.resolve(answer); await oldRequest.promise; });
    expect(result.current.busy).toBe(true);
    expect(result.current.messages).toHaveLength(1);
    await act(async () => { newRequest.resolve({ ...answer, answer: 'New answer.' }); await newRequest.promise; });
    expect(result.current.messages.map((message) => message.content)).toEqual(['New question', 'New answer.']);
  });

  it('classifies exact guardrail text and never alters it', async () => {
    askMock.mockResolvedValue({ ...answer, answer: ABSTENTION_ANSWER });
    const { result } = renderHook(() => useConversation(2000));
    await act(async () => { result.current.submit('Outside question'); });
    expect(result.current.messages[1]).toMatchObject({ content: ABSTENTION_ANSWER, answerKind: 'abstention' });
  });

  it('keeps transport failures distinct from dataset answers', async () => {
    askMock.mockRejectedValue(new ApiError('network', 'Cannot reach the API.'));
    const { result } = renderHook(() => useConversation(2000));
    await act(async () => { result.current.submit('Question'); });
    expect(result.current.messages[1]).toMatchObject({ answerKind: 'error', errorKind: 'network', content: 'Cannot reach the API.', latencyMs: null });
  });

  it('rejects empty and oversized Unicode questions before any POST', () => {
    const { result } = renderHook(() => useConversation(3));
    act(() => {
      expect(result.current.submit('   ')).toBe(false);
      expect(result.current.submit('\u{1F600}'.repeat(4))).toBe(false);
    });
    expect(askMock).not.toHaveBeenCalled();
  });

  it('aborts the active request on unmount', () => {
    askMock.mockReturnValue(new Promise(() => {}));
    const { result, unmount } = renderHook(() => useConversation(2000));
    act(() => { result.current.submit('Question'); });
    const requestSignal = askMock.mock.calls[0][1];
    unmount();
    expect(requestSignal.aborted).toBe(true);
  });
});
