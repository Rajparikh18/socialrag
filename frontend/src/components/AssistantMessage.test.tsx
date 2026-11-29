import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ABSTENTION_ANSWER, RESULT_LIMIT_ANSWER, STEP_LIMIT_ANSWER } from '../lib/format';
import type { AssistantEntry } from '../lib/types';
import { AssistantMessage } from './AssistantMessage';

const message: AssistantEntry = { id: 'test-assistant', role: 'assistant', content: 'A **dataset** response.', latencyMs: 934, answerKind: 'dataset' };

describe('assistant responses', () => {
  it('labels a successful answer as a Dataset response with latency in ms', () => {
    render(<AssistantMessage message={message} />);
    expect(screen.getByText('Dataset response')).toBeInTheDocument();
    expect(screen.getByText('934 ms')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Copy dataset response' })).toBeInTheDocument();
  });

  it.each([
    { answerKind: 'abstention', content: ABSTENTION_ANSWER, badge: 'Outside the dataset' },
    { answerKind: 'result-limit', content: RESULT_LIMIT_ANSWER, badge: 'Result limit' },
    { answerKind: 'step-limit', content: STEP_LIMIT_ANSWER, badge: 'Step limit' },
  ] as const)('distinguishes $answerKind without changing the original answer', ({ badge, ...entry }) => {
    render(<AssistantMessage message={{ ...message, ...entry }} />);
    expect(screen.getByText(entry.content)).toBeInTheDocument();
    expect(screen.getByText(badge)).toBeInTheDocument();
    expect(screen.getByText('Dataset response')).toBeInTheDocument();
  });

  it('does not present a transport failure as a grounded answer', () => {
    render(<AssistantMessage message={{ ...message, answerKind: 'error', errorKind: 'network', content: 'Cannot reach the API.', latencyMs: null }} />);
    expect(screen.getByText('Connection error')).toBeInTheDocument();
    expect(screen.getByText('Not a dataset answer')).toBeInTheDocument();
    expect(screen.getByText('Latency unavailable')).toBeInTheDocument();
    expect(screen.queryByText('Dataset response')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Copy error response' })).toBeInTheDocument();
  });

  it('copies the unmodified answer, not the rendered Markdown', async () => {
    const original = '  ## Original\n\n**Exact** text.  ';
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    render(<AssistantMessage message={{ ...message, content: original }} />);
    fireEvent.click(screen.getByRole('button', { name: 'Copy dataset response' }));
    await waitFor(() => expect(screen.getByText('Copied')).toBeInTheDocument());
    expect(writeText).toHaveBeenCalledExactlyOnceWith(original);
  });

  it('visibly handles a clipboard failure and selects an accessible manual fallback', async () => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: vi.fn().mockRejectedValue(new Error('Denied')) } });
    render(<AssistantMessage message={message} />);
    fireEvent.click(screen.getByRole('button', { name: 'Copy dataset response' }));
    const fallback = await screen.findByRole('textbox', { name: 'Response text for manual copying' });
    expect(fallback).toHaveValue(message.content);
    expect(fallback).toHaveFocus();
    expect(screen.getByText('Clipboard access is unavailable. Select and copy the response below.')).toBeVisible();
  });

  it('renders safe Markdown without executing HTML, unsafe links, or remote images', () => {
    const content = 'Hello **dataset**.\n\n<script>alert(1)</script>\n\n<img src=x onerror=alert(1)>\n\n[Unsafe](javascript:alert(1))\n\n[External](https://example.com/post)\n\n![Tracking pixel](https://unsafe.example/pixel.png)';
    const { container } = render(<AssistantMessage message={{ ...message, content }} />);
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    expect(screen.queryByRole('link', { name: 'Unsafe' })).toBeNull();
    const link = screen.getByRole('link', { name: 'External' });
    expect(link).toHaveAttribute('href', 'https://example.com/post');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(screen.getByText('[Image: Tracking pixel]')).toBeInTheDocument();
  });
});
