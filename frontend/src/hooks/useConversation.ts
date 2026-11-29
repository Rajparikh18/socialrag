import { useEffect, useRef, useState } from 'react';
import { ApiError, askQuestion } from '../lib/api';
import { classifyAnswer, questionLength } from '../lib/format';
import type { ChatEntry } from '../lib/types';

export function useConversation(maxQuestionLength: number) {
  const [messages, setMessages] = useState<ChatEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const sequence = useRef(0);
  const request = useRef<{ token: number; controller: AbortController } | null>(null);

  useEffect(() => () => {
    request.current?.controller.abort();
    request.current = null;
    sequence.current += 1;
  }, []);

  function submit(question: string): boolean {
    if (request.current || !question.trim() || questionLength(question) > maxQuestionLength) return false;
    const token = ++sequence.current;
    const controller = new AbortController();
    request.current = { token, controller };
    const content = question.trim();
    setMessages((previous) => [...previous, { id: `${token}-user`, role: 'user', content }]);
    setBusy(true);
    setAnnouncement('Searching the social-media dataset. The response will arrive when complete.');

    // Only explicit submission starts a POST, never a render or an effect.
    void askQuestion(content, controller.signal).then((response) => {
      if (request.current?.token !== token) return;
      setMessages((previous) => [...previous, {
        id: `${token}-assistant`, role: 'assistant', content: response.answer,
        latencyMs: response.latency_ms, answerKind: classifyAnswer(response.answer),
      }]);
      setAnnouncement('Dataset response received.');
    }).catch((error: unknown) => {
      if (request.current?.token !== token || controller.signal.aborted) return;
      const failure = error instanceof ApiError ? error
        : new ApiError('service', 'The request could not be completed. Please try again.');
      setMessages((previous) => [...previous, {
        id: `${token}-assistant`, role: 'assistant', content: failure.message,
        latencyMs: failure.latencyMs, answerKind: 'error', errorKind: failure.kind,
      }]);
      setAnnouncement(`Request failed. ${failure.message}`);
    }).finally(() => {
      if (request.current?.token !== token) return;
      request.current = null;
      setBusy(false);
    });
    return true;
  }

  function clear() {
    request.current?.controller.abort();
    request.current = null;
    sequence.current += 1;
    setMessages([]);
    setBusy(false);
    setAnnouncement('Chat cleared. Any pending response has been discarded.');
  }

  return { messages, busy, announcement, submit, clear };
}
