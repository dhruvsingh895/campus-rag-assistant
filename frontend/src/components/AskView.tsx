import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import { readStoredAdminKey, storeAdminKey } from '../adminKey';
import { DEMO_MODE, DemoModeError, askQuestion, submitFeedback, uploadDocument } from '../api';
import { DEMO_SUGGESTED_QUESTIONS } from '../demoData';
import { formatBytes } from '../format';
import {
  MAX_LOCAL_FILE_BYTES,
  answerFromLocalDocument,
  loadLocalDocument,
  type LocalDocument,
} from '../localDocumentQa';
import type { AskResponse, DocumentItem } from '../types';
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
  documents: DocumentItem[];
  onDocumentsChanged: () => Promise<void> | void;
}

const SUGGESTED_QUESTIONS = [
  'What is the minimum attendance requirement for each course?',
  'Are final examinations open-book?',
  'If my course syllabus does not mention AI tools, am I allowed to use a chatbot for my essay?',
  'How much does an official transcript cost?',
];

export function AskView({ documents, onDocumentsChanged }: AskViewProps) {
  const [question, setQuestion] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [asking, setAsking] = useState(false);
  const endRef = useRef<HTMLDivElement | null>(null);
  const counter = useRef(0);

  // Static-demo only: a PDF/TXT parsed and searched entirely in this browser.
  const [localDoc, setLocalDoc] = useState<LocalDocument | null>(null);
  const [localLoading, setLocalLoading] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  // Live mode only: upload to the backend index and scope questions to one indexed document.
  const [adminKey, setAdminKey] = useState(readStoredAdminKey);
  const [liveFile, setLiveFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [scopedDocumentId, setScopedDocumentId] = useState('');
  const liveFileInputRef = useRef<HTMLInputElement | null>(null);

  const suggestions = DEMO_MODE ? DEMO_SUGGESTED_QUESTIONS : SUGGESTED_QUESTIONS;
  const scopedDocument = documents.find((doc) => doc.id === scopedDocumentId) ?? null;
  const scopeValue = scopedDocument ? scopedDocumentId : '';
  const busy = asking || uploading || localLoading;

  useEffect(() => {
    if (turns.length > 0 && endRef.current?.scrollIntoView) {
      endRef.current.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [turns.length]);

  async function submit(text: string) {
    const trimmed = text.trim();
    if (trimmed.length < 2 || asking || uploading || localLoading) return;
    counter.current += 1;
    const id = `turn-${counter.current}`;
    setTurns((current) => [...current, { id, question: trimmed, loading: true }]);
    setQuestion('');
    setAsking(true);
    try {
      const response = localDoc
        ? answerFromLocalDocument(localDoc, trimmed)
        : await askQuestion(trimmed, { documentId: scopedDocument?.id ?? null });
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

  async function handleLocalFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setLocalError(null);
    setLocalLoading(true);
    try {
      const parsed = await loadLocalDocument(file);
      setLocalDoc(parsed);
      setTurns([]);
      setQuestion('');
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : 'Could not read this file.');
    } finally {
      setLocalLoading(false);
    }
  }

  function removeLocalFile() {
    setLocalDoc(null);
    setLocalError(null);
    setTurns([]);
    setQuestion('');
  }

  function handleLiveFileChange(event: ChangeEvent<HTMLInputElement>) {
    setUploadError(null);
    setUploadNotice(null);
    setLiveFile(event.target.files?.[0] ?? null);
  }

  async function handleLiveUpload(event: FormEvent) {
    event.preventDefault();
    if (!liveFile) {
      setUploadError('Choose a PDF or TXT file first.');
      return;
    }
    if (!/\.(pdf|txt)$/i.test(liveFile.name)) {
      setUploadError('Only .pdf and .txt files are accepted.');
      return;
    }
    if (liveFile.size > MAX_LOCAL_FILE_BYTES) {
      setUploadError('File is too large. The maximum size is 10 MB.');
      return;
    }
    const key = adminKey.trim();
    if (!key) {
      setUploadError('Enter the admin key before uploading.');
      return;
    }
    setUploading(true);
    setUploadError(null);
    setUploadNotice(null);
    try {
      const document = await uploadDocument(liveFile, key);
      storeAdminKey(key);
      setAdminKey(key);
      setLiveFile(null);
      if (liveFileInputRef.current) liveFileInputRef.current.value = '';
      await onDocumentsChanged();
      setScopedDocumentId(document.id);
      setTurns([]);
      setUploadNotice(
        `Uploaded "${document.filename}" (${document.page_count} page${
          document.page_count === 1 ? '' : 's'
        }, ${document.chunk_count} chunk${document.chunk_count === 1 ? '' : 's'}${
          document.flagged_chunks > 0 ? `, ${document.flagged_chunks} flagged passage(s)` : ''
        }). Questions now search only this document.`,
      );
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : 'Upload failed.');
    } finally {
      setUploading(false);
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
          disabled={busy}
        >
          {suggestion}
        </button>
      ))}
    </div>
  );

  const demoFilePanel = DEMO_MODE ? (
    <section className="file-scope file-scope--local" aria-label="Ask about your own file">
      <div className="file-scope__header">
        <div>
          <h3>Ask about your own file</h3>
          <p className="muted small">
            Upload a PDF or TXT (up to 10 MB). It is read and searched only in this browser tab —
            nothing is sent anywhere and no LLM is called.
          </p>
        </div>
        <span
          className="tag tag--browser"
          title="Keyword search over the uploaded file with verbatim sentence quotes; not the Ollama RAG pipeline"
        >
          Browser-only · extractive
        </span>
      </div>

      {localDoc && (
        <div className="local-file">
          <div className="local-file__info">
            <strong>{localDoc.filename}</strong>
            <span>
              {localDoc.pageCount} page{localDoc.pageCount === 1 ? '' : 's'} ·{' '}
              {localDoc.chunks.length} passage{localDoc.chunks.length === 1 ? '' : 's'} ·{' '}
              {localDoc.wordCount.toLocaleString()} words · {formatBytes(localDoc.sizeBytes)}
              {localDoc.flaggedChunks > 0
                ? ` · ${localDoc.flaggedChunks} flagged passage${
                    localDoc.flaggedChunks === 1 ? '' : 's'
                  } skipped`
                : ''}
            </span>
          </div>
          <button type="button" className="btn btn--ghost btn--small" onClick={removeLocalFile}>
            Remove file
          </button>
        </div>
      )}

      <div className="file-scope__upload">
        <label className="file-scope__label" htmlFor="local-file-input">
          {localDoc ? 'Replace file' : 'Choose a PDF or TXT'}
        </label>
        <input
          id="local-file-input"
          type="file"
          accept=".pdf,.txt,application/pdf,text/plain"
          onChange={(event) => void handleLocalFileChange(event)}
          disabled={localLoading}
        />
        {localLoading && (
          <span className="muted small" role="status">
            Reading &amp; indexing in your browser…
          </span>
        )}
      </div>

      {localError && (
        <p className="notice notice--error" role="alert">
          {localError}
        </p>
      )}

      {localDoc && (
        <p className="muted small file-scope__hint">
          Ask in your own words. Personal-document questions like name, contact details, summary,
          experience, skills, education, and projects use line-aware section routing; everything is
          quoted verbatim with a page citation.
        </p>
      )}
    </section>
  ) : null;

  const liveUploadPanel = !DEMO_MODE ? (
    <section className="file-scope" aria-label="Ask about a document">
      <div className="file-scope__header">
        <div>
          <h3>Ask about a document</h3>
          <p className="muted small">
            Upload a PDF or TXT to the index (admin key required), or focus questions on one already
            indexed file. Uploads are embedded by the backend and answered by the live LLM.
          </p>
        </div>
        <div className="file-scope__scope">
          <label htmlFor="doc-scope">Document scope</label>
          <select
            id="doc-scope"
            value={scopeValue}
            onChange={(event) => setScopedDocumentId(event.target.value)}
          >
            <option value="">All indexed documents ({documents.length})</option>
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.filename}
              </option>
            ))}
          </select>
        </div>
      </div>

      <form className="file-scope__upload" onSubmit={(event) => void handleLiveUpload(event)}>
        <label className="file-scope__label" htmlFor="ask-doc-file">
          Upload a PDF or TXT to ask about
        </label>
        <input
          id="ask-doc-file"
          ref={liveFileInputRef}
          type="file"
          accept=".pdf,.txt,application/pdf,text/plain"
          onChange={handleLiveFileChange}
          disabled={uploading}
        />
        <label className="sr-only" htmlFor="ask-admin-key">
          Admin key for uploads
        </label>
        <input
          id="ask-admin-key"
          type="password"
          value={adminKey}
          onChange={(event) => setAdminKey(event.target.value)}
          placeholder="Admin key"
          autoComplete="off"
          spellCheck={false}
          disabled={uploading}
        />
        <button
          type="submit"
          className="btn btn--primary btn--small"
          disabled={uploading || !liveFile}
        >
          {uploading ? 'Uploading & indexing…' : 'Upload & ask about it'}
        </button>
      </form>

      {scopedDocument && (
        <p className="scope-pill" role="status">
          <span>
            Questions now search only <strong>{scopedDocument.filename}</strong>.
          </span>
          <button
            type="button"
            className="btn btn--ghost btn--small"
            onClick={() => setScopedDocumentId('')}
          >
            Search all documents
          </button>
        </p>
      )}

      {uploadError && (
        <p className="notice notice--error" role="alert">
          {uploadError}
        </p>
      )}
      {uploadNotice && (
        <p className="notice notice--success" role="status">
          {uploadNotice}
        </p>
      )}
    </section>
  ) : null;

  return (
    <section className="ask-view" aria-label="Ask a question">
      {demoFilePanel}
      {liveUploadPanel}

      {turns.length === 0 && (
        <div className="intro">
          <h2>
            {DEMO_MODE
              ? localDoc
                ? `Ask about ${localDoc.filename}`
                : 'Explore the static RAG showcase'
              : 'Ask the university rules assistant'}
          </h2>
          {DEMO_MODE ? (
            localDoc ? (
              <>
                <p>
                  Browser-only extractive preview: this searches the file you just loaded, finds
                  matching lines or résumé-style sections, quotes them verbatim, and cites the
                  page. No LLM or server is involved.
                </p>
                <p className="notice notice--demo">
                  The file stays in this browser tab. Remove it to return to the recorded Ollama
                  samples.
                </p>
              </>
            ) : (
              <>
                <p>
                  This showcase replays real answers recorded from the local Ollama stack on the
                  fictional Northbridge University corpus. Each recorded answer keeps its file, page,
                  quote, full passage, and refusal state — but there is no live backend or LLM on this
                  page.
                </p>
                <p className="notice notice--demo">
                  Pick a recorded sample question below, or upload your own PDF/TXT above to search it
                  privately in your browser. Typing any other question without a file shows a
                  static-demo notice instead of a live answer.
                </p>
              </>
            )
          ) : (
            <p>
              Answers are generated only from the uploaded documents and always include citations with
              the source file, page, and quoted passage. If the documents do not contain the answer, the
              assistant refuses instead of guessing.
            </p>
          )}
          {!DEMO_MODE && documents.length === 0 && (
            <p className="notice notice--warning">
              No documents are indexed yet. Upload a PDF or TXT in the box above (admin key required) or
              open the <strong>Admin</strong> tab.
            </p>
          )}
          {!localDoc && chips}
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
                    ? localDoc
                      ? 'Searching your file in the browser…'
                      : 'Loading the recorded answer…'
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

      {DEMO_MODE && !localDoc && turns.length > 0 && (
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
          placeholder={
            localDoc
              ? `Ask about ${localDoc.filename}…`
              : 'Ask about attendance, exams, fees, library rules…'
          }
          maxLength={1000}
          rows={2}
          disabled={busy}
        />
        <div className="ask-form__actions">
          <span className="ask-form__hint">
            {localDoc
              ? 'Answers are quoted from your file · Enter to send'
              : 'Enter to send · Shift+Enter for a new line'}
          </span>
          <button
            type="submit"
            className="btn btn--primary"
            disabled={busy || question.trim().length < 2}
          >
            {asking ? (localDoc ? 'Searching…' : 'Thinking…') : 'Ask'}
          </button>
        </div>
      </form>
    </section>
  );
}
