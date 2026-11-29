import { useEffect, useRef, useState } from 'react';
import { Check, Clock3, Copy, Layers3, LoaderCircle, ShieldCheck, TriangleAlert } from 'lucide-react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { formatNumber, safeMarkdownUrl } from '../lib/format';
import type { ApiErrorKind, AssistantEntry } from '../lib/types';

const ERROR_LABELS: Record<ApiErrorKind, string> = {
  network: 'Connection error', timeout: 'Request timed out', service: 'Service error',
  validation: 'Question not accepted', protocol: 'Unexpected response',
};
const BOUNDARY_LABELS = { abstention: 'Outside the dataset', 'result-limit': 'Result limit', 'step-limit': 'Step limit' };

const markdownComponents: Components = {
  a: ({ href, children }) => href ? <a href={href} target="_blank" rel="noopener noreferrer">{children}</a> : <span>{children}</span>,
  img: ({ alt }) => <span className="markdown-image-label">{alt ? `[Image: ${alt}]` : '[Image omitted]'}</span>,
  table: ({ children }) => <div className="markdown-table-scroll" role="region" aria-label="Response table" tabIndex={0}><table>{children}</table></div>,
};

export function AssistantMessage({ message }: { message: AssistantEntry }) {
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'fallback'>('idle');
  const fallbackRef = useRef<HTMLTextAreaElement>(null);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const mounted = useRef(true);
  const isError = message.answerKind === 'error';
  const isBoundary = !isError && message.answerKind !== 'dataset';
  const label = isError ? ERROR_LABELS[message.errorKind ?? 'service'] : 'Dataset response';

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; clearTimeout(copyTimer.current); };
  }, []);

  useEffect(() => {
    if (copyState === 'fallback') {
      fallbackRef.current?.focus();
      fallbackRef.current?.select();
    }
  }, [copyState]);

  async function copy() {
    clearTimeout(copyTimer.current);
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(message.content);
      if (!mounted.current) return;
      clearTimeout(copyTimer.current);
      setCopyState('copied');
      copyTimer.current = setTimeout(() => setCopyState('idle'), 2000);
    } catch {
      if (mounted.current) setCopyState('fallback');
    }
  }

  return (
    <article className="assistant-message" data-tone={isError ? 'error' : isBoundary ? 'boundary' : 'normal'} aria-labelledby={`${message.id}-label`}>
      <div className="assistant-heading">
        <span className="assistant-avatar" aria-hidden="true">{isError ? <TriangleAlert size={17} strokeWidth={1.7} /> : isBoundary ? <ShieldCheck size={17} strokeWidth={1.7} /> : <Layers3 size={17} strokeWidth={1.7} />}</span>
        <span className="assistant-label" id={`${message.id}-label`}>{label}</span>
        {isError ? <span className="response-badge">Not a dataset answer</span>
          : isBoundary ? <span className="response-badge">{BOUNDARY_LABELS[message.answerKind as keyof typeof BOUNDARY_LABELS]}</span> : null}
      </div>
      <div className="answer-content">
        <ReactMarkdown skipHtml remarkPlugins={[remarkGfm]} components={markdownComponents} urlTransform={safeMarkdownUrl}>{message.content}</ReactMarkdown>
      </div>
      <div className="response-footer">
        <span className="response-latency tabular-nums"><Clock3 size={12} aria-hidden="true" />{message.latencyMs === null ? 'Latency unavailable' : `${formatNumber(message.latencyMs)} ms`}</span>
        <button className="copy-button" type="button" aria-label={isError ? 'Copy error response' : 'Copy dataset response'} onClick={() => { void copy(); }}>
          {copyState === 'copied' ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}<span>{copyState === 'copied' ? 'Copied' : 'Copy'}</span>
        </button>
        <span className="sr-only" role="status">{copyState === 'copied' ? 'Response copied to clipboard.' : ''}</span>
      </div>
      {copyState === 'fallback' && <div className="copy-fallback">
        <p role="status">Clipboard access is unavailable. Select and copy the response below.</p>
        <textarea ref={fallbackRef} readOnly value={message.content} aria-label="Response text for manual copying" rows={4} />
      </div>}
    </article>
  );
}

export function PendingResponse() {
  return (
    <article className="assistant-message pending-response" aria-label="Waiting for dataset response" aria-busy="true">
      <div className="assistant-heading"><span className="assistant-avatar" aria-hidden="true"><LoaderCircle size={17} className="spin" /></span><span className="assistant-label">Query in progress</span><span className="typing-dots" aria-hidden="true"><i /><i /><i /></span></div>
      <p className="pending-description">Retrieving and reasoning over your dataset.</p>
      <div className="answer-skeleton" aria-hidden="true"><span /><span /><span /></div>
      <p className="pending-note">The complete response will appear here. This API does not stream.</p>
    </article>
  );
}
