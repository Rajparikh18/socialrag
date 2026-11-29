import { useEffect, useState } from 'react';
import { ApiError, getDatasetStats, getHealth } from '../lib/api';
import type { DatasetStats, Health } from '../lib/types';

export type ConnectionState = 'checking' | 'connected' | 'degraded' | 'offline';

export interface BackendState {
  connection: ConnectionState;
  health: Health | null;
  stats: DatasetStats | null;
  refreshing: boolean;
  healthError: ApiError | null;
  statsError: ApiError | null;
  statsStale: boolean;
  lastChecked: number | null;
}

export const POLL_INTERVAL_MS = 60_000;

export function useBackendState() {
  const [refreshKey, setRefreshKey] = useState(0);
  const [state, setState] = useState<BackendState>({
    connection: 'checking', health: null, stats: null, refreshing: true,
    healthError: null, statsError: null, statsStale: false, lastChecked: null,
  });

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    let running = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function poll() {
      if (!active || running) return;
      running = true;
      setState((previous) => ({ ...previous, refreshing: true }));
      const [health, stats] = await Promise.allSettled([
        getHealth(controller.signal), getDatasetStats(controller.signal),
      ]);
      if (!active) return;
      setState((previous) => {
        const next = { ...previous, refreshing: false, lastChecked: Date.now() };
        if (health.status === 'fulfilled') {
          next.health = health.value.health;
          next.connection = health.value.httpOk && health.value.health.status === 'ok'
            && health.value.health.qdrant.status === 'connected' ? 'connected' : 'degraded';
          next.healthError = next.connection === 'degraded'
            ? new ApiError('service', 'The API is reachable, but the dataset connection needs attention.', null, health.value.httpStatus)
            : null;
        } else {
          next.connection = 'offline';
          next.healthError = health.reason instanceof ApiError ? health.reason
            : new ApiError('network', 'Cannot reach the API. Check the API address and reconnect.');
        }
        if (stats.status === 'fulfilled') {
          next.stats = stats.value;
          next.statsError = null;
          next.statsStale = false;
        } else {
          next.statsError = stats.reason instanceof ApiError ? stats.reason
            : new ApiError('service', 'Dataset details are currently unavailable.');
          next.statsStale = previous.stats !== null;
        }
        return next;
      });
      running = false;
      timer = setTimeout(() => { void poll(); }, POLL_INTERVAL_MS);
    }

    void poll();
    return () => {
      active = false;
      controller.abort();
      clearTimeout(timer);
    };
  }, [refreshKey]);

  return { ...state, refresh: () => setRefreshKey((previous) => previous + 1) };
}
