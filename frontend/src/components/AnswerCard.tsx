import { useMemo, useState } from 'react';
import { DEMO_MODE } from '../api';
import type { AskResponse, FeedbackResponse } from '../types';
import { formatMs } from '../format';
import { SourceCard } from './SourceCard';

interface AnswerCardProps {
  turnId: string;
  response: AskResponse;
  onFeedback: (
    queryId: string,
    helpful: boolean,
    comment?: string | null,
  ) => Promise<FeedbackResponse>;
}

const CITATION_PATTERN = /(\[\d+\])/g;

export function AnswerCard({ turnId, response, onFeedback }: AnswerCardProps) {
  const [activeSource, setActiveSource] = useState<number | null>(null);
  const [vote, setVote] = useState<'up' | 'down' | null>(null);
  const [comment, setComment] = useState('');
  const [commentOpen, setCommentOpen] = useState(false);
  const [sending, setSending] = useState(false);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [feedbackMessage, setFeedbackMessage] = useState<string | null>(null);
  const isBrowserPreview = response.provider === 'browser';

  const sourceIndexes = useMemo(
    () => new Set(response.sources.map((source) => source.index)),
    [response.sources],
  );

  const answerNodes = useMemo(() => {
    const parts = response.answer.split(CITATION_PATTERN);
    return parts.map((part, index) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (match) {
        const sourceIndex = Number(match[1]);
        if (sourceIndexes.has(sourceIndex)) {
          const isActive = activeSource === sourceIndex;
          return (
            <button
              key={index}
              type="button"
              className={`citation-link${isActive ? ' citation-link--active' : ''}`}
              onClick={() => setActiveSource(sourceIndex)}
              aria-label={`Show source ${sourceIndex}`}
              aria-pressed={isActive}
            >
              {part}
            </button>
          );
        }
      }
      return <span key={index}>{part}</span>;
    });
  }, [response.answer, sourceIndexes, activeSource]);

  async function sendFeedback(helpful: boolean, includeComment = false) {
    setSending(true);
    setFeedbackError(null);
    try {
      const trimmed = comment.trim();
      const result = await onFeedback(
        response.query_id,
        helpful,
        includeComment && trimmed ? trimmed : undefined,
      );
      setVote(result.helpful ? 'up' : 'down');
      setFeedbackMessage(
        includeComment && trimmed ? 'Feedback and comment saved. Thank you!' : 'Thank you for your feedback.',
      );
      if (includeComment) setCommentOpen(false);
    } catch (error) {
      setFeedbackError(error instanceof Error ? error.message : 'Could not save feedback.');
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="answer-card">
      {response.refused ? (
        <div className="refusal" role="status">
          <span className="refusal__icon" aria-hidden="true">
            !
          </span>
          <div>
            <strong className="refusal__title">Not found in the uploaded documents</strong>
            <p className="refusal__text">{response.answer}</p>
            <p className="refusal__hint">
              {isBrowserPreview
                ? 'This browser-only preview returns only sentences found in your uploaded file, so it will not guess. Try rephrasing the question with words used in the document.'
                : 'The assistant only answers from uploaded files, so it will not guess. Try rephrasing the question or ask an administrator to upload the relevant document.'}
            </p>
          </div>
        </div>
      ) : (
        <>
          <p className="answer-text">{answerNodes}</p>
          {response.sources.length > 0 && (
            <section className="sources" aria-label="Sources">
              <div className="sources__header">
                <h4>Sources ({response.sources.length})</h4>
                <span className="sources__hint">
                  Select a citation number or a source card to inspect its passage.
                </span>
              </div>
              <div className="sources__grid">
                {response.sources.map((source) => (
                  <SourceCard
                    key={`${source.chunk_id}-${source.index}`}
                    source={source}
                    active={activeSource === source.index}
                    onSelect={(index) =>
                      setActiveSource((current) => (current === index ? null : index))
                    }
                    elementId={`${turnId}-source-${source.index}`}
                  />
                ))}
              </div>
            </section>
          )}
        </>
      )}

      <footer className="answer-footer">
        <div className="answer-footer__meta">
          {DEMO_MODE &&
            (isBrowserPreview ? (
              <span
                className="recorded-badge recorded-badge--local"
                title="Extractive keyword-search answer produced in your browser; no LLM or network request"
              >
                browser preview
              </span>
            ) : (
              <span
                className="recorded-badge"
                title="Recorded response from the local Ollama stack; not generated live in this browser"
              >
                recorded
              </span>
            ))}
          <span>{response.model}</span>
          <span>{response.provider}</span>
          <span>{response.retrieval_mode} retrieval</span>
          <span title={`Retrieval ${response.retrieval_ms} ms, generation ${response.generation_ms} ms`}>
            {formatMs(response.latency_ms)}
          </span>
          <span>
            {response.usage.prompt_tokens + response.usage.completion_tokens} tokens
          </span>
        </div>

        <div className="feedback">
          {DEMO_MODE ? (
            <span className="feedback__disabled">
              {isBrowserPreview
                ? 'Browser-only preview: feedback is disabled.'
                : 'Feedback is disabled in this static demo.'}
            </span>
          ) : (
            <>
              <span className="feedback__label">Was this helpful?</span>
              <div className="feedback__buttons">
                <button
                  type="button"
                  className={`btn btn--icon${vote === 'up' ? ' btn--selected' : ''}`}
                  onClick={() => void sendFeedback(true)}
                  disabled={sending}
                  aria-pressed={vote === 'up'}
                  aria-label="Helpful"
                  title="Helpful"
                >
                  Helpful
                </button>
                <button
                  type="button"
                  className={`btn btn--icon${vote === 'down' ? ' btn--selected' : ''}`}
                  onClick={() => void sendFeedback(false)}
                  disabled={sending}
                  aria-pressed={vote === 'down'}
                  aria-label="Not helpful"
                  title="Not helpful"
                >
                  Not helpful
                </button>
                {vote && !commentOpen && (
                  <button
                    type="button"
                    className="btn btn--ghost btn--small"
                    onClick={() => setCommentOpen(true)}
                    disabled={sending}
                  >
                    Add a comment
                  </button>
                )}
              </div>
              {feedbackMessage && (
                <span className="feedback__success" role="status">
                  {feedbackMessage}
                </span>
              )}
              {feedbackError && (
                <span className="feedback__error" role="alert">
                  {feedbackError}
                </span>
              )}
              {commentOpen && (
                <form
                  className="feedback__comment"
                  onSubmit={(event) => {
                    event.preventDefault();
                    void sendFeedback(vote !== 'down', true);
                  }}
                >
                  <textarea
                    value={comment}
                    onChange={(event) => setComment(event.target.value)}
                    placeholder="Optional: what was wrong or especially useful?"
                    maxLength={1000}
                    rows={2}
                    aria-label="Feedback comment"
                  />
                  <button
                    type="submit"
                    className="btn btn--primary btn--small"
                    disabled={sending || !vote}
                  >
                    {sending ? 'Sending…' : 'Send comment'}
                  </button>
                </form>
              )}
            </>
          )}
        </div>
      </footer>
    </div>
  );
}
