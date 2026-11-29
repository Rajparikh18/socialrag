import { useLayoutEffect, useRef, useState } from 'react';
import { ArrowDown, BookOpen, PanelLeftClose, PanelLeftOpen, ShieldCheck, Trash2 } from 'lucide-react';
import { AssistantMessage, PendingResponse } from './components/AssistantMessage';
import { Composer } from './components/Composer';
import { ConnectionStatus } from './components/ConnectionStatus';
import { Modal } from './components/Modal';
import { PromptLibrary } from './components/PromptLibrary';
import { Sidebar } from './components/Sidebar';
import { ThemeToggle } from './components/ThemeToggle';
import { Welcome } from './components/Welcome';
import { useBackendState } from './hooks/useBackendState';
import { useConversation } from './hooks/useConversation';
import { useTheme } from './hooks/useTheme';
import { DEFAULT_MAX_QUESTION_LENGTH } from './lib/format';

export default function App() {
  const backend = useBackendState();
  const maxLength = backend.health?.max_question_length ?? DEFAULT_MAX_QUESTION_LENGTH;
  const conversation = useConversation(maxLength);
  const theme = useTheme();
  const [draft, setDraft] = useState('');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [focusRequest, setFocusRequest] = useState(0);
  const [showLatest, setShowLatest] = useState(false);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const nearBottom = useRef(true);
  const forceScroll = useRef(false);
  const previousCount = useRef(0);

  function scrollToLatest(behavior: ScrollBehavior = 'smooth') {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    scroller.scrollTo({ top: scroller.scrollHeight, behavior: reducedMotion ? 'auto' : behavior });
    nearBottom.current = true;
    setShowLatest(false);
  }

  useLayoutEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    if (conversation.messages.length === 0) {
      scroller.scrollTop = 0;
      nearBottom.current = true;
      setShowLatest(false);
    } else if (forceScroll.current || nearBottom.current) {
      scrollToLatest(forceScroll.current ? 'auto' : 'smooth');
    } else if (conversation.messages.length > previousCount.current) {
      setShowLatest(true);
    }
    forceScroll.current = false;
    previousCount.current = conversation.messages.length;
  }, [conversation.messages.length, conversation.busy]);

  function focusQuestion() {
    setMobileOpen(false);
    setFocusRequest((previous) => previous + 1);
  }

  function selectExample(question: string) {
    setDraft(question);
    focusQuestion();
  }

  function submit(question: string) {
    const accepted = conversation.submit(question);
    if (accepted) forceScroll.current = true;
    return accepted;
  }

  function clearChat() {
    conversation.clear();
    setDraft('');
    nearBottom.current = true;
    focusQuestion();
  }

  return (
    <div className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      <a className="skip-link" href="#question">Skip to question</a>
      <aside className="desktop-sidebar" id="desktop-sidebar" aria-label="Dataset sidebar">
        <Sidebar backend={backend} collapsed={sidebarCollapsed} onReconnect={backend.refresh} onFocusQuestion={focusQuestion} onSelectExample={selectExample} onExpand={() => setSidebarCollapsed(false)} />
      </aside>
      <Modal open={mobileOpen} onClose={() => setMobileOpen(false)} label="Dataset sidebar" className="mobile-sidebar-dialog" id="mobile-sidebar">
        <div className="mobile-sidebar-panel"><Sidebar backend={backend} mobile onClose={() => setMobileOpen(false)} onReconnect={backend.refresh} onFocusQuestion={focusQuestion} onSelectExample={selectExample} onExpand={() => setSidebarCollapsed(false)} /></div>
      </Modal>

      <main className="workspace" id="workspace">
        <header className="workspace-header">
          <div className="header-navigation">
            <button className="icon-button desktop-sidebar-toggle" type="button" aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!sidebarCollapsed} aria-controls="desktop-sidebar" onClick={() => setSidebarCollapsed((previous) => !previous)}>
              {sidebarCollapsed ? <PanelLeftOpen size={19} strokeWidth={1.6} aria-hidden="true" /> : <PanelLeftClose size={19} strokeWidth={1.6} aria-hidden="true" />}
            </button>
            <button className="icon-button mobile-sidebar-toggle" type="button" aria-label="Open sidebar" aria-expanded={mobileOpen} aria-controls="mobile-sidebar" onClick={() => setMobileOpen(true)}><PanelLeftOpen size={20} strokeWidth={1.6} aria-hidden="true" /></button>
            <div className="header-breadcrumb"><span className="desktop-breadcrumb">Workspace<span className="breadcrumb-separator">/</span></span><span className="breadcrumb-current">Ask your dataset</span><span className="mobile-brand">SocialRAG</span></div>
          </div>
          <div className="header-actions">
            <span className="mobile-connection"><ConnectionStatus state={backend.connection} compact /></span>
            <button className="header-button examples-button" type="button" aria-label="Open prompt library" onClick={() => setLibraryOpen(true)}><BookOpen size={15} strokeWidth={1.7} aria-hidden="true" /><span>Examples</span></button>
            <button className="header-button clear-button" type="button" aria-label="Clear chat" title="Clear this chat and discard any pending response" disabled={conversation.messages.length === 0 && !conversation.busy} onClick={clearChat}><Trash2 size={15} strokeWidth={1.7} aria-hidden="true" /><span>Clear chat</span></button>
            <span className="header-divider" aria-hidden="true" />
            <ThemeToggle preference={theme.preference} onChange={theme.setPreference} />
          </div>
        </header>

        <div className="workspace-scroll" ref={scrollRef} onScroll={() => {
          const scroller = scrollRef.current;
          if (!scroller) return;
          nearBottom.current = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
          if (nearBottom.current) setShowLatest(false);
        }}>
          {conversation.messages.length === 0 ? <Welcome backend={backend} onReconnect={backend.refresh} onSelect={selectExample} /> : (
            <section className="conversation" aria-label="Conversation">
              <div className="conversation-heading"><span className="eyebrow">This conversation</span><span>Each question is independent</span></div>
              <div className="conversation-messages">
                {conversation.messages.map((message) => message.role === 'user' ? (
                  <article className="user-message" aria-label="Your question" key={message.id}><span className="user-label">You</span><p>{message.content}</p></article>
                ) : <AssistantMessage message={message} key={message.id} />)}
                {conversation.busy && <PendingResponse />}
              </div>
            </section>
          )}
        </div>

        <div className="composer-area">
          {showLatest && <button className="jump-latest" type="button" onClick={() => scrollToLatest()}><ArrowDown size={13} aria-hidden="true" />New response</button>}
          <div className="composer-width"><Composer value={draft} onChange={setDraft} onSubmit={submit} busy={conversation.busy} maxLength={maxLength} inputRef={inputRef} focusRequest={focusRequest} />
            <footer className="workspace-footer"><span><ShieldCheck size={12} strokeWidth={1.7} aria-hidden="true" />Bounded dataset answers. No general-knowledge responses.</span><span className="independent-footer" title="No conversation history is sent to the API">Independent questions</span></footer>
          </div>
        </div>
        <p className="sr-only" role="status" aria-live="polite" aria-atomic="true">{conversation.announcement}</p>
      </main>

      <PromptLibrary open={libraryOpen} onClose={() => setLibraryOpen(false)} onSelect={selectExample} />
    </div>
  );
}
