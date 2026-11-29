import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, getDatasetStats, getHealth } from '../lib/api';
import { deferred, healthFixture, statsFixture } from '../test/fixtures';
import { POLL_INTERVAL_MS, useBackendState } from './useBackendState';

vi.mock('../lib/api', async (importOriginal) => ({
  ...await importOriginal<typeof import('../lib/api')>(), getHealth: vi.fn(), getDatasetStats: vi.fn(),
}));
const healthMock = vi.mocked(getHealth);
const statsMock = vi.mocked(getDatasetStats);

beforeEach(() => {
  vi.useFakeTimers();
  healthMock.mockReset().mockResolvedValue({ health: healthFixture, httpOk: true, httpStatus: 200 });
  statsMock.mockReset().mockResolvedValue(statsFixture);
});
afterEach(() => { vi.useRealTimers(); });

describe('live backend state', () => {
  it('starts with loading and no fabricated dataset values', async () => {
    const { result } = renderHook(useBackendState);
    expect(result.current.connection).toBe('checking');
    expect(result.current.stats).toBeNull();
    expect(result.current.health).toBeNull();
    await act(async () => {});
    expect(result.current.connection).toBe('connected');
    expect(result.current.stats).toEqual(statsFixture);
  });

  it('never shows connected on non-2xx health, even if its body says ok', async () => {
    healthMock.mockResolvedValue({ health: healthFixture, httpOk: false, httpStatus: 503 });
    const { result } = renderHook(useBackendState);
    await act(async () => {});
    expect(result.current.connection).toBe('degraded');
    expect(result.current.health).toEqual(healthFixture);
  });

  it('requires a connected Qdrant status as well as HTTP success', async () => {
    healthMock.mockResolvedValue({ health: { ...healthFixture, qdrant: { ...healthFixture.qdrant, status: 'unavailable' } }, httpOk: true, httpStatus: 200 });
    const { result } = renderHook(useBackendState);
    await act(async () => {});
    expect(result.current.connection).toBe('degraded');
  });

  it('cannot infer connection from statistics when health is offline', async () => {
    healthMock.mockRejectedValue(new ApiError('network', 'Cannot reach the API.'));
    const { result } = renderHook(useBackendState);
    await act(async () => {});
    expect(result.current.connection).toBe('offline');
    expect(result.current.stats).toEqual(statsFixture);
  });

  it('polls only after a batch settles and clears timers on unmount', async () => {
    const { unmount } = renderHook(useBackendState);
    await act(async () => {});
    expect(healthMock).toHaveBeenCalledTimes(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS); });
    expect(healthMock).toHaveBeenCalledTimes(2);
    expect(statsMock).toHaveBeenCalledTimes(2);
    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('does not overlap polls during a slow cold start', async () => {
    healthMock.mockReturnValue(new Promise(() => {}));
    const { unmount } = renderHook(useBackendState);
    await act(async () => { await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 3); });
    expect(healthMock).toHaveBeenCalledTimes(1);
    const requestSignal = healthMock.mock.calls[0][0];
    unmount();
    expect(requestSignal.aborted).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('reconnect aborts the old batch and ignores its stale results', async () => {
    const pending = deferred<Awaited<ReturnType<typeof getHealth>>>();
    healthMock.mockReturnValueOnce(pending.promise);
    const { result } = renderHook(useBackendState);
    const oldSignal = healthMock.mock.calls[0][0];
    await act(async () => { result.current.refresh(); });
    expect(oldSignal.aborted).toBe(true);
    expect(result.current.connection).toBe('connected');
    await act(async () => { pending.resolve({ health: healthFixture, httpOk: false, httpStatus: 503 }); await pending.promise; });
    expect(result.current.connection).toBe('connected');
  });

  it('marks a retained overview as stale when refreshing stats fails', async () => {
    const { result } = renderHook(useBackendState);
    await act(async () => {});
    statsMock.mockRejectedValue(new ApiError('service', 'Stats unavailable.'));
    await act(async () => { await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS); });
    expect(result.current.stats).toEqual(statsFixture);
    expect(result.current.statsStale).toBe(true);
    expect(result.current.statsError?.message).toBe('Stats unavailable.');
  });
});
