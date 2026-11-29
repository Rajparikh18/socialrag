import { StrictMode } from 'react';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { askQuestion } from './lib/api';
import App from './App';

vi.mock('./hooks/useBackendState', async () => {
  const { backendFixture } = await import('./test/fixtures');
  return { useBackendState: () => ({ ...backendFixture, refresh: vi.fn() }) };
});
vi.mock('./lib/api', async (importOriginal) => ({ ...await importOriginal<typeof import('./lib/api')>(), askQuestion: vi.fn() }));
const askMock = vi.mocked(askQuestion);
beforeEach(() => { askMock.mockReset(); });

describe('workspace interactions', () => {
  it('groups all six sidebar examples and fills the composer without sending', async () => {
    const user = userEvent.setup();
    render(<App />);
    const sidebar = screen.getByRole('complementary', { name: 'Dataset sidebar' });
    expect(within(sidebar).getAllByRole('button', { name: /^Use sidebar example:/ })).toHaveLength(6);
    expect(within(sidebar).getByRole('heading', { name: 'Comment Retrieval' })).toBeInTheDocument();
    await user.click(within(sidebar).getByRole('button', { name: 'Use sidebar example: Which post has the highest likes?' }));
    expect(screen.getByRole('textbox', { name: 'Ask a question about your dataset' })).toHaveValue('Which post has the highest likes?');
    expect(screen.getByRole('textbox')).toHaveFocus();
    expect(askMock).not.toHaveBeenCalled();
  });

  it('populates and focuses curated examples without silently submitting', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('button', { name: 'Use example: Show posts with more than 1000 likes' }));
    const input = screen.getByRole('textbox', { name: 'Ask a question about your dataset' });
    expect(input).toHaveValue('Show posts with more than 1000 likes');
    expect(input).toHaveFocus();
    expect(askMock).not.toHaveBeenCalled();
  });

  it('sends a single request under StrictMode and renders the actual response', async () => {
    askMock.mockResolvedValue({ answer: 'The dataset mentions Jaipur.', latency_ms: 42, status: 'success' });
    const user = userEvent.setup();
    render(<StrictMode><App /></StrictMode>);
    await user.click(screen.getByRole('button', { name: 'Use example: What are people saying about Jaipur?' }));
    await user.keyboard('{Enter}');
    expect(askMock).toHaveBeenCalledTimes(1);
    expect(await screen.findByText('The dataset mentions Jaipur.')).toBeInTheDocument();
    expect(screen.getByText('42 ms')).toBeInTheDocument();
    expect(screen.getByRole('textbox')).toHaveValue('');
  });

  it('honors the system default and only persists a theme preference', async () => {
    const user = userEvent.setup();
    render(<App />);
    expect(screen.getByRole('button', { name: 'Use system theme' })).toHaveAttribute('aria-pressed', 'true');
    await user.click(screen.getByRole('button', { name: 'Use dark theme' }));
    expect(document.documentElement).toHaveAttribute('data-theme', 'dark');
    expect(localStorage.getItem('socialrag-theme')).toBe('dark');
    expect(localStorage.length).toBe(1);
    await user.click(screen.getByRole('button', { name: 'Use system theme' }));
    expect(document.documentElement).toHaveAttribute('data-theme', 'light');
  });

  it('uses an accessible mobile dialog that closes on Escape and restores focus', async () => {
    const user = userEvent.setup();
    render(<App />);
    const trigger = screen.getByRole('button', { name: 'Open sidebar' });
    await user.click(trigger);
    const dialog = screen.getByRole('dialog', { name: 'Dataset sidebar' });
    expect(dialog).toHaveAttribute('open');
    expect(within(dialog).getByRole('button', { name: 'Close sidebar' })).toHaveFocus();
    fireEvent(dialog, new Event('cancel', { cancelable: true }));
    await waitFor(() => expect(dialog).not.toHaveAttribute('open'));
    expect(trigger).toHaveFocus();
  });

  it('closes the prompt dialog and focuses the populated composer', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('button', { name: 'Open prompt library' }));
    const dialog = screen.getByRole('dialog', { name: 'Prompt library' });
    await user.click(within(dialog).getByRole('button', { name: 'Use example: What is the average number of shares?' }));
    await waitFor(() => expect(screen.getByRole('textbox')).toHaveFocus());
    expect(screen.getByRole('textbox')).toHaveValue('What is the average number of shares?');
    expect(dialog).not.toHaveAttribute('open');
    expect(askMock).not.toHaveBeenCalled();
  });
});
