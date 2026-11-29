import { useRef, useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { Composer } from './Composer';

function Harness({ initial = '', busy = false, maxLength = 2000, onSubmit = () => true }: { initial?: string; busy?: boolean; maxLength?: number; onSubmit?: (value: string) => boolean }) {
  const [value, setValue] = useState(initial);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  return <Composer value={value} onChange={setValue} onSubmit={onSubmit} busy={busy} maxLength={maxLength} inputRef={inputRef} focusRequest={0} />;
}

describe('question composer', () => {
  it('sends once on Enter and clears only an accepted draft', async () => {
    const onSubmit = vi.fn(() => true);
    const user = userEvent.setup();
    render(<Harness onSubmit={onSubmit} />);
    const input = screen.getByRole('textbox', { name: 'Ask a question about your dataset' });
    await user.type(input, 'Find posts about Jaipur{Enter}');
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith('Find posts about Jaipur');
    expect(input).toHaveValue('');
  });

  it('inserts a newline on Shift+Enter without submitting', async () => {
    const onSubmit = vi.fn(() => true);
    const user = userEvent.setup();
    render(<Harness onSubmit={onSubmit} />);
    const input = screen.getByRole('textbox');
    await user.type(input, 'First line');
    await user.keyboard('{Shift>}{Enter}{/Shift}Second line');
    expect(input).toHaveValue('First line\nSecond line');
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('does not submit while an IME composition is active or native composing is reported', () => {
    const onSubmit = vi.fn(() => true);
    render(<Harness initial="Question" onSubmit={onSubmit} />);
    const input = screen.getByRole('textbox');
    fireEvent.compositionStart(input);
    fireEvent.keyDown(input, { key: 'Enter', code: 'Enter' });
    fireEvent.compositionEnd(input);
    fireEvent.keyDown(input, { key: 'Enter', code: 'Enter', isComposing: true });
    fireEvent.keyDown(input, { key: 'Enter', code: 'Enter', keyCode: 229 });
    expect(onSubmit).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: 'Enter', code: 'Enter' });
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it('counts emoji as code points and permits the exact backend boundary', () => {
    render(<Harness initial={'\u{1F600}'.repeat(3)} maxLength={3} />);
    expect(screen.getByLabelText('3 of 3 characters')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Send question' })).toBeEnabled();
    expect(screen.getByRole('textbox')).not.toHaveAttribute('maxlength');
  });

  it('blocks oversized sends and shows visible accessible feedback', () => {
    const onSubmit = vi.fn(() => true);
    render(<Harness initial={'\u{1F600}'.repeat(3) + 'a'} maxLength={3} onSubmit={onSubmit} />);
    expect(screen.getByRole('button', { name: 'Send question' })).toBeDisabled();
    expect(screen.getByRole('alert')).toHaveTextContent('1 character over the limit');
    fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' });
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('keeps the next draft editable but cannot send while a request is busy', () => {
    const onSubmit = vi.fn(() => true);
    render(<Harness initial="Next question" busy onSubmit={onSubmit} />);
    const input = screen.getByRole('textbox');
    expect(input).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Waiting for dataset response' })).toBeDisabled();
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onSubmit).not.toHaveBeenCalled();
    expect(input).toHaveValue('Next question');
  });

  it('auto-expands with a bounded height for long drafts', () => {
    render(<Harness />);
    const input = screen.getByRole('textbox');
    Object.defineProperty(input, 'scrollHeight', { configurable: true, value: 400 });
    fireEvent.change(input, { target: { value: 'A long draft with multiple lines' } });
    expect(input).toHaveStyle({ height: '160px', overflowY: 'auto' });
  });
});
