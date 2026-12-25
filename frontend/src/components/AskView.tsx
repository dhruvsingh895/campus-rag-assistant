import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { DEMO_MODE, DemoModeError, askQuestion, submitFeedback } from '../api';
import { DEMO_SUGGESTED_QUESTIONS } from '../demoData';
import type { AskResponse } from '../types';
import { AnswerCard } from './AnswerCard';

interface Turn {
  id: string;
  question: string;
  loading: boolean;
  response?: AskResponse;
  error?: string;
  demoNotice?: boolean;
}

interface AskViewProps {
  documentCount: number;
}

const SUGGESTED_QUESTIONS = [
  'What is the minimum attendance requirement for each course?',
  'Are final examinations open-book?',
  'If my course syllabus does not mention AI tools, am I allowed to use a chatbot for my essay?',
  'How much does an official transcript cost?',
];

export function AskView({ documentCount }: AskViewProps) {
  const [question, setQuestion] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [asking, setAsking] = useState(false);
  const endRef = useRef<HTMLDivElement | null>(null);
  const counter = useRef(0);
  const suggestions = DEMO_MODE ? DEMO_SUGGESTED_QUESTIONS : SUGGESTED_QUESTIONS;

  useEffect(() => {
    if (turns.length > 0 && endRef.current?.scrollIntoView) {
      endRef.current.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [turns.length]);

  async function submit(text: string) {
    const trimmed = text.trim();
    if (trimmed.length < 2 || asking) return;
    counter.current += 1;
    const id = `turn-${counter.current}`;
    setTurns((current) => [...current, { id, question: trimmed, loading: true }]);
    setQuestion('');
    setAsking(true);
    try {
      const response = await askQuestion(trimmed);
      setTurns((current) =>
        current.map((turn) => (turn.id === id ? { ...turn, loading: false, response } : turn)),
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Something went wrong. Please try again.';
      const demoNotice = error instanceof DemoModeError;
      setTurns((current) =>
        current.map((turn) =>
          turn.id === id ? { ...turn, loading: false, error: message, demoNotice } : turn,
        ),
      );
    } finally {
      setAsking(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void submit(question);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void submit(question);
    }
  }

  const chips = (
    <div
      className="chips"
      aria-label={DEMO_MODE ? 'Recorded sample questions' : 'Example questions'}
    >
      {suggestions.map((suggestion) => (
        <button
          key={suggestion}
          type="button"
          className="chip"
          onClick={() => void submit(suggestion)}
          disabled={asking}
        >
          {suggestion}
        </button>
      ))}
    </div>
  );

  return (
    <section className="ask-view" aria-label="Ask a question">
      {turns.length === 0 && (
        <div className="intro">
          <h2>{DEMO_MODE ? 'Explore the static RAG showcase' : 'Ask the university rules assistant'}</h2>
          {DEMO_MODE ? (
            <>
              <p>
                This showcase replays real answers recorded from the local Ollama stack on the
                fictional Northbridge University corpus. Each recorded answer keeps its file, page,
                quote, full passage, and refusal state — but there is no live backend or LLM on this
                page.
              </p>
              <p className="notice notice--demo">
                Pick a recorded sample question below. Typing any other question shows a static-demo
                notice instead of a live answer.
              </p>
            </>
          ) : (
            <p>
              Answers are generated only from the uploaded documents and always include citations with
              the source file, page, and quoted passage. If the documents do not contain the answer,
              the assistant refuses instead of guessing.
            </p>
          )}
          {!DEMO_MODE && documentCount === 0 && (
            <p className="notice notice--warning">
              No documents are indexed yet. Open the <strong>Admin</strong> tab to upload PDF or TXT
              files.
            </p>
          )}
          {chips}
        </div>
      )}

      <div className="thread">
        {turns.map((turn) => (
          <article key={turn.id} className="turn">
            <div className="question-bubble">
              <span className="question-bubble__label">You asked</span>
              <p>{turn.question}</p>
            </div>
            {turn.loading && (
              <div className="answer-card answer-card--loading" role="status" aria-live="polite">
                <span className="spinner" aria-hidden="true" />
                <span>
                  {DEMO_MODE
                    ? 'Loading the recorded answer…'
                    : 'Searching the documents and drafting a cited answer…'}
                </span>
              </div>
            )}
            {turn.error &&
              (turn.demoNotice ? (
                <div className="answer-card answer-card--demo" role="status">
                  <strong>Static demo — live questions are disabled.</strong>
                  <p>{turn.error}</p>
                </div>
              ) : (
                <div className="answer-card answer-card--error" role="alert">
                  <strong>Could not get an answer.</strong> {turn.error}
                </div>
              ))}
            {turn.response && (
              <AnswerCard
                turnId={turn.id}
                response={turn.response}
                onFeedback={(queryId, helpful, comment) =>
                  submitFeedback({ query_id: queryId, helpful, comment })
                }
              />
            )}
          </article>
        ))}
        <div ref={endRef} />
      </div>

      {DEMO_MODE && turns.length > 0 && (
        <div className="demo-samples">
          <span className="demo-samples__label">Try another recorded sample</span>
          {chips}
        </div>
      )}

      <form className="ask-form" onSubmit={handleSubmit}>
        <label className="sr-only" htmlFor="question-input">
          Your question
        </label>
        <textarea
          id="question-input"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about attendance, exams, fees, library rules…"
          maxLength={1000}
          rows={2}
          disabled={asking}
        />
        <div className="ask-form__actions">
          <span className="ask-form__hint">Enter to send · Shift+Enter for a new line</span>
          <button
            type="submit"
            className="btn btn--primary"
            disabled={asking || question.trim().length < 2}
          >
            {asking ? 'Thinking…' : 'Ask'}
          </button>
        </div>
      </form>
    </section>
  );
}
