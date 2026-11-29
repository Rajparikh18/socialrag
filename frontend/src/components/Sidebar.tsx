import { CalendarDays, Cpu, Database, Layers3, MessageSquareText, RefreshCw, ShieldCheck, X } from 'lucide-react';
import type { BackendState } from '../hooks/useBackendState';
import { formatDateRange, formatNumber } from '../lib/format';
import { ConnectionStatus } from './ConnectionStatus';
import { PROMPT_GROUPS } from './PromptLibrary';

interface SidebarProps {
  backend: BackendState;
  collapsed?: boolean;
  mobile?: boolean;
  onClose?: () => void;
  onReconnect: () => void;
  onFocusQuestion: () => void;
  onSelectExample: (question: string) => void;
  onExpand: () => void;
}

export function Sidebar({ backend, collapsed = false, mobile = false, onClose, onReconnect, onFocusQuestion, onSelectExample, onExpand }: SidebarProps) {
  const posts = backend.stats?.total_posts ?? backend.health?.post_count;
  const prefix = mobile ? 'mobile' : 'desktop';

  return (
    <div className={`sidebar-content ${collapsed ? 'is-compact' : ''}`}>
      <div className="sidebar-brand">
        <div className="brand-row">
          <span className="brand-mark" aria-hidden="true"><Layers3 size={21} strokeWidth={1.7} /></span>
          {!collapsed && <span className="brand-name">SocialRAG<span className="brand-period">.</span></span>}
          {mobile && <button className="icon-button drawer-close" type="button" aria-label="Close sidebar" onClick={onClose}><X size={18} aria-hidden="true" /></button>}
        </div>
        <ConnectionStatus state={backend.connection} compact={collapsed} />
      </div>

      <div className="sidebar-scroll">
        <nav className="sidebar-nav" aria-label="Workspace navigation">
          {!collapsed && <p className="eyebrow nav-eyebrow">Workspace</p>}
          <button className="workspace-nav-item" type="button" aria-label="Focus dataset question" title="Ask your dataset" onClick={onFocusQuestion}>
            <MessageSquareText size={17} strokeWidth={1.7} aria-hidden="true" />
            {!collapsed && <><span>Ask your dataset</span><span className="nav-active-mark" aria-hidden="true" /></>}
          </button>
        </nav>

        {collapsed ? (
          <button className="compact-overview-button icon-button" type="button" aria-label="Expand dataset overview" title="Dataset overview" onClick={onExpand}>
            <Database size={18} strokeWidth={1.7} aria-hidden="true" />
          </button>
        ) : (
          <section className="dataset-overview" aria-labelledby={`${prefix}-dataset-title`}>
            <div className="flex items-center justify-between section-heading">
              <h2 className="eyebrow" id={`${prefix}-dataset-title`}>Dataset overview</h2>
              <button className="icon-button refresh-button" type="button" aria-label="Refresh dataset connection and statistics" title="Refresh connection and dataset" disabled={backend.refreshing} onClick={onReconnect}>
                <RefreshCw size={14} className={backend.refreshing ? 'spin' : ''} aria-hidden="true" />
              </button>
            </div>
            <div className="dataset-metrics">
              <div className="dataset-metric">
                <span className="metric-label">Posts</span>
                {posts !== undefined ? <strong className="metric-value tabular-nums" title={!backend.stats ? 'Post count from the health endpoint' : undefined}>{formatNumber(posts)}</strong>
                  : backend.refreshing ? <><span className="metric-skeleton" aria-hidden="true" /><span className="sr-only">Loading post count</span></>
                    : <strong className="metric-value metric-unavailable" aria-label="Post count unavailable">-</strong>}
              </div>
              <div className="dataset-metric">
                <span className="metric-label">Comments</span>
                {backend.stats ? <strong className="metric-value tabular-nums">{formatNumber(backend.stats.total_comments)}</strong>
                  : backend.refreshing ? <><span className="metric-skeleton" aria-hidden="true" /><span className="sr-only">Loading comment count</span></>
                    : <strong className="metric-value metric-unavailable" aria-label="Comment count unavailable">-</strong>}
              </div>
            </div>
            <div className="dataset-date">
              <CalendarDays size={14} strokeWidth={1.7} aria-hidden="true" />
              <div><span className="detail-label">Date range</span><p>{backend.stats ? formatDateRange(backend.stats.date_range) : backend.refreshing ? 'Loading dates...' : 'Date range unavailable'}</p></div>
            </div>
            <div className="dataset-hashtags">
              <h3 className="detail-label">Frequent hashtags</h3>
              {backend.stats ? backend.stats.top_hashtags.length ? (
                <ul className="hashtag-list" aria-label="Top dataset hashtags">
                  {backend.stats.top_hashtags.slice(0, 6).map(({ tag, count }, index) => (
                    <li key={`${tag}-${index}`} className="hashtag" title={`${formatNumber(count)} occurrences`}>
                      <span>{tag.startsWith('#') ? tag : `#${tag}`}</span><span className="hashtag-count tabular-nums">{formatNumber(count)}</span>
                    </li>
                  ))}
                </ul>
              ) : <p className="dataset-empty">No hashtags in the dataset.</p>
                : backend.refreshing ? <div className="hashtag-skeletons" aria-label="Loading hashtags"><span /><span /><span /></div>
                  : <p className="dataset-empty">Hashtags unavailable.</p>}
            </div>
            {backend.statsError && <p className="dataset-note">{backend.statsStale ? 'Showing the last received overview.' : 'Some dataset details are unavailable.'} Reconnect to refresh.</p>}
            {backend.health && <div className="collection-detail"><Database size={12} aria-hidden="true" /><span>{backend.health.qdrant.mode === 'cloud' ? 'Cloud' : 'Local'} collection</span><code>{backend.health.qdrant.collection}</code></div>}
          </section>
        )}
        {!collapsed && (
          <section className="sidebar-prompts" aria-labelledby={`${prefix}-prompts-title`}>
            <h2 className="eyebrow" id={`${prefix}-prompts-title`}>Example prompts</h2>
            <p className="sidebar-prompts-hint">Choose a starting point. Send when ready.</p>
            {PROMPT_GROUPS.map(({ id, title, Icon, questions }) => (
              <section className="sidebar-prompt-group" key={id}>
                <h3><Icon size={12} strokeWidth={1.7} aria-hidden="true" />{title}</h3>
                {questions.map((question) => (
                  <button type="button" key={question} aria-label={`Use sidebar example: ${question}`} onClick={() => onSelectExample(question)}>
                    {question}
                  </button>
                ))}
              </section>
            ))}
          </section>
        )}
      </div>

      <div className="sidebar-footer">
        {collapsed ? <ShieldCheck size={19} strokeWidth={1.5} aria-label="Answers are bounded by your dataset" /> : <>
          <div className="evidence-note"><ShieldCheck size={17} strokeWidth={1.6} aria-hidden="true" /><div><strong>Evidence, not guesswork.</strong><p>Answers stay within your posts and comments. Nothing from the open web.</p></div></div>
          {backend.connection !== 'connected' && <button className="reconnect-link" type="button" disabled={backend.refreshing} onClick={onReconnect}><RefreshCw size={13} className={backend.refreshing ? 'spin' : ''} aria-hidden="true" />{backend.refreshing ? 'Checking the API...' : 'Reconnect to the API'}</button>}
          <div className="model-label" title={backend.health?.model}><Cpu size={12} aria-hidden="true" /><span className="truncate">{backend.health?.model ?? 'Model details pending'}</span></div>
        </>}
      </div>
    </div>
  );
}
