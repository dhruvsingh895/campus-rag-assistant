import { DEMO_MODE } from '../api';
import type { DocumentItem } from '../types';
import { documentKind, formatBytes, formatDate } from '../format';

interface DocumentsViewProps {
  documents: DocumentItem[];
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
}

export function DocumentsView({ documents, loading, error, onRefresh }: DocumentsViewProps) {
  return (
    <section className="panel" aria-label="Indexed documents">
      <div className="panel__header">
        <div>
          <h2>{DEMO_MODE ? 'Indexed documents (snapshot)' : 'Indexed documents'}</h2>
          <p className="muted">
            {DEMO_MODE
              ? `Snapshot of the ${documents.length} document${documents.length === 1 ? '' : 's'} indexed on 22 Dec 2026 for the recorded answers (300/40 chunking).`
              : `${documents.length} document${documents.length === 1 ? '' : 's'} available to the assistant.`}
          </p>
        </div>
        {DEMO_MODE ? (
          <span
            className="tag tag--snapshot"
            title="Static snapshot; no live database is queried on this page."
          >
            Static snapshot
          </span>
        ) : (
          <button type="button" className="btn btn--ghost" onClick={onRefresh} disabled={loading}>
            {loading ? 'Refreshing…' : 'Refresh'}
          </button>
        )}
      </div>

      {error && (
        <p className="notice notice--error" role="alert">
          {error}
        </p>
      )}

      {!error && !loading && documents.length === 0 && (
        <p className="notice">No documents have been uploaded yet.</p>
      )}

      <ul className="doc-list">
        {documents.map((doc) => (
          <li key={doc.id} className="doc-card">
            <div className="doc-card__main">
              <span className={`tag tag--${documentKind(doc.content_type, doc.filename).toLowerCase()}`}>
                {documentKind(doc.content_type, doc.filename)}
              </span>
              <div>
                <h3 className="doc-card__name">{doc.filename}</h3>
                <p className="doc-card__meta">
                  {doc.page_count} page{doc.page_count === 1 ? '' : 's'} · {doc.chunk_count} chunk
                  {doc.chunk_count === 1 ? '' : 's'} · {formatBytes(doc.size_bytes)} · uploaded{' '}
                  {formatDate(doc.created_at)}
                </p>
              </div>
            </div>
            {doc.flagged_chunks > 0 && (
              <span
                className="tag tag--flagged"
                title="Passages that look like prompt-injection attempts. They are kept as untrusted data and never followed as instructions."
              >
                {doc.flagged_chunks} flagged passage{doc.flagged_chunks === 1 ? '' : 's'}
              </span>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
