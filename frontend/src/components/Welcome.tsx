import { ArrowRight, LoaderCircle, RefreshCw, Telescope, TriangleAlert } from 'lucide-react';
import type { BackendState } from '../hooks/useBackendState';
import { API_BASE } from '../lib/api';
import { PromptGroups } from './PromptLibrary';

export function Welcome({ backend, onReconnect, onSelect }: { backend: BackendState; onReconnect: () => void; onSelect: (question: string) => void }) {
  return (
    <section className="welcome" aria-labelledby="welcome-title">
      <div className="welcome-intro">
        <div className="welcome-kicker"><span className="welcome-icon"><Telescope size={16} strokeWidth={1.6} aria-hidden="true" /></span><span className="eyebrow">A closer look at the conversation</span></div>
        <h1 id="welcome-title">Your dataset.<br /><em>A clearer perspective.</em></h1>
        <p className="welcome-description">Find the conversation, compare the numbers, and follow the comments. Ask a question. Let your data do the talking.</p>
        <div className="welcome-principle"><span className="principle-line" aria-hidden="true" /><span>Grounded answers. A well-defined point of view.</span></div>
      </div>

      {backend.connection !== 'connected' && (
        <div className="api-notice" data-state={backend.connection}>
          {backend.refreshing && !backend.healthError ? <LoaderCircle size={17} className="spin" aria-hidden="true" /> : <TriangleAlert size={17} aria-hidden="true" />}
          <div className="min-w-0">
            <strong>{backend.connection === 'checking' ? 'Connecting to your dataset' : backend.connection === 'degraded' ? 'The dataset needs attention' : 'The API is not connected'}</strong>
            <p>{backend.healthError?.message ?? 'Hosted APIs may need a moment to wake up. You can prepare a question while it connects.'}</p>
            {backend.connection === 'offline' && <p className="api-address">API address: <code>{API_BASE}</code></p>}
          </div>
          <button className="notice-reconnect" type="button" disabled={backend.refreshing} onClick={onReconnect}><RefreshCw size={13} className={backend.refreshing ? 'spin' : ''} aria-hidden="true" /><span>{backend.refreshing ? 'Checking' : 'Reconnect'}</span></button>
        </div>
      )}

      <div className="question-library-heading"><h2 className="eyebrow">Start with a question</h2><span>Examples fill the composer <ArrowRight size={12} aria-hidden="true" /></span></div>
      <PromptGroups onSelect={onSelect} />
    </section>
  );
}
