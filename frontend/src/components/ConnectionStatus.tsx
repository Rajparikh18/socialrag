import type { ConnectionState } from '../hooks/useBackendState';

const LABELS: Record<ConnectionState, string> = {
  checking: 'Connecting',
  connected: 'Dataset connected',
  degraded: 'Service degraded',
  offline: 'Not connected',
};

export function ConnectionStatus({ state, compact = false }: { state: ConnectionState; compact?: boolean }) {
  return (
    <span className={`connection-status ${compact ? 'connection-compact' : ''}`} data-state={state} role="status">
      <span className="connection-dot" aria-hidden="true" />
      <span className={compact ? 'sr-only' : ''}>{LABELS[state]}</span>
    </span>
  );
}
