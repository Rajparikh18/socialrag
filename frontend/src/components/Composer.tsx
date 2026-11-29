import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';
import { ArrowUp, CornerDownLeft, LoaderCircle } from 'lucide-react';
import { formatNumber, questionLength } from '../lib/format';

interface ComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: (value: string) => boolean;
  busy: boolean;
  maxLength: number;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  focusRequest: number;
}

function fitTextarea(input: HTMLTextAreaElement) {
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
  input.style.overflowY = input.scrollHeight > 160 ? 'auto' : 'hidden';
}

export function Composer({ value, onChange, onSubmit, busy, maxLength, inputRef, focusRequest }: ComposerProps) {
  const composing = useRef(false);
  const [emptyAttempt, setEmptyAttempt] = useState(false);
  const count = questionLength(value);
  const tooLong = count > maxLength;
  const empty = !value.trim();

  useLayoutEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    fitTextarea(input);
  }, [value, inputRef]);

  useEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    let width = input.clientWidth;
    const resize = () => {
      if (input.clientWidth !== width) {
        width = input.clientWidth;
        fitTextarea(input);
      }
    };
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', resize);
      return () => window.removeEventListener('resize', resize);
    }
    const observer = new ResizeObserver(resize);
    observer.observe(input);
    return () => observer.disconnect();
  }, [inputRef]);

  useEffect(() => {
    if (!focusRequest) return;
    const input = inputRef.current;
    input?.focus();
    input?.setSelectionRange(input.value.length, input.value.length);
  }, [focusRequest, inputRef]);

  function send() {
    if (busy || tooLong) return;
    if (empty) { setEmptyAttempt(true); return; }
    if (onSubmit(value)) {
      onChange('');
      setEmptyAttempt(false);
    }
  }

  return (
    <form className={`composer ${tooLong ? 'composer-invalid' : ''}`} aria-label="Ask a dataset question" onSubmit={(event) => { event.preventDefault(); send(); }}>
      <label className="sr-only" htmlFor="question">Ask a question about your dataset</label>
      <textarea
        id="question"
        name="question"
        ref={inputRef}
        value={value}
        rows={1}
        placeholder="Ask your dataset a question..."
        aria-describedby={`composer-counter composer-hint${tooLong || (emptyAttempt && empty) ? ' composer-error' : ''}`}
        aria-invalid={tooLong || (emptyAttempt && empty)}
        onChange={(event) => { onChange(event.target.value); setEmptyAttempt(false); }}
        onCompositionStart={() => { composing.current = true; }}
        onCompositionEnd={() => { composing.current = false; }}
        onKeyDown={(event) => {
          if (event.key !== 'Enter' || event.shiftKey || composing.current || event.nativeEvent.isComposing || event.keyCode === 229) return;
          event.preventDefault();
          send();
        }}
      />
      {tooLong ? <p id="composer-error" className="composer-error" role="alert">{formatNumber(count - maxLength)} {count - maxLength === 1 ? 'character' : 'characters'} over the limit. Shorten your question before sending.</p>
        : emptyAttempt && empty ? <p id="composer-error" className="composer-error" role="alert">Write a question before sending.</p> : null}
      <div className="composer-toolbar">
        <span className="keyboard-hint" id="composer-hint"><CornerDownLeft size={12} aria-hidden="true" /><span>Enter to send<span className="newline-hint">, Shift+Enter for a new line</span></span></span>
        <div className="composer-actions">
          <span className={`character-counter tabular-nums ${tooLong ? 'counter-invalid' : ''}`} id="composer-counter" aria-label={`${count} of ${maxLength} characters`}>{formatNumber(count)}<span> / {formatNumber(maxLength)}</span></span>
          <button className="send-button" type="submit" aria-label={busy ? 'Waiting for dataset response' : 'Send question'} title={busy ? 'Waiting for a response' : 'Send question'} disabled={busy || empty || tooLong}>
            {busy ? <LoaderCircle size={18} className="spin" aria-hidden="true" /> : <ArrowUp size={19} strokeWidth={2} aria-hidden="true" />}
          </button>
        </div>
      </div>
    </form>
  );
}
