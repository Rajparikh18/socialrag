import { ArrowUpRight, BarChart3, MessagesSquare, Search, ShieldCheck, SlidersHorizontal, X } from 'lucide-react';
import { Modal } from './Modal';

export const PROMPT_GROUPS = [
  { id: 'search', title: 'Semantic Search', Icon: Search, questions: ['What are people saying about Jaipur?'] },
  { id: 'analytics', title: 'Deterministic Analytics', Icon: BarChart3, questions: ['Which post has the highest likes?', 'What is the average number of shares?'] },
  { id: 'metadata', title: 'Metadata Filtering', Icon: SlidersHorizontal, questions: ['Show posts with more than 1000 likes'] },
  { id: 'comments', title: 'Comment Retrieval', Icon: MessagesSquare, questions: ['Find posts about books and show their comments'] },
  { id: 'guardrail', title: 'Guardrail / Abstention Test', Icon: ShieldCheck, questions: ['What is the capital of Rajasthan?'] },
] as const;

export function PromptGroups({ onSelect }: { onSelect: (question: string) => void }) {
  return (
    <div className="prompt-grid">
      {PROMPT_GROUPS.map(({ id, title, Icon, questions }) => (
        <section className={`prompt-card group-${id}`} key={id}>
          <h3 className="prompt-card-title"><Icon size={16} strokeWidth={1.6} aria-hidden="true" /><span>{title}</span></h3>
          <div className="prompt-card-questions">
            {questions.map((question) => (
              <button type="button" key={question} className="example-question" aria-label={`Use example: ${question}`} onClick={() => onSelect(question)}>
                <span>{question}</span><ArrowUpRight size={15} strokeWidth={1.6} aria-hidden="true" />
              </button>
            ))}
          </div>
          {id === 'guardrail' && <p className="boundary-caption">Try a question outside the dataset.</p>}
        </section>
      ))}
    </div>
  );
}

export function PromptLibrary({ open, onClose, onSelect }: { open: boolean; onClose: () => void; onSelect: (question: string) => void }) {
  return (
    <Modal open={open} onClose={onClose} label="Prompt library" className="prompt-dialog">
      <div className="dialog-panel prompt-dialog-panel">
        <div className="dialog-heading flex items-start justify-between gap-4">
          <div><p className="eyebrow">A starting point</p><h2>Find your next question.</h2></div>
          <button className="icon-button" type="button" aria-label="Close prompt library" onClick={onClose}><X size={20} aria-hidden="true" /></button>
        </div>
        <p className="prompt-dialog-intro">Choose an example to fill the composer. Nothing is sent until you press send.</p>
        <PromptGroups onSelect={(question) => { onClose(); onSelect(question); }} />
      </div>
    </Modal>
  );
}
