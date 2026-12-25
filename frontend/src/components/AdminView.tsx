import { useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import { DEMO_MODE, deleteDocument, uploadDocument } from '../api';
import { documentKind, formatBytes } from '../format';
import type { DocumentItem } from '../types';

interface AdminViewProps {
  documents: DocumentItem[];
  onChanged: () => Promise<void> | void;
}

const STORAGE_KEY = 'campus-rag-admin-key';

function readStoredKey(): string {
  try {
    return window.sessionStorage.getItem(STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
}

function storeKey(value: string) {
  try {
    if (value) window.sessionStorage.setItem(STORAGE_KEY, value);
    else window.sessionStorage.removeItem(STORAGE_KEY);
  } catch {
    // sessionStorage can be disabled; the key still works for this page view.
  }
}

export function AdminView(props: AdminViewProps) {
  return DEMO_MODE ? <DemoAdminView documents={props.documents} /> : <LiveAdminView {...props} />;
}

function DemoAdminView({ documents }: { documents: DocumentItem[] }) {
  return (
    <section className="panel" aria-label="Admin">
      <div className="panel__header">
        <div>
          <h2>Admin: manage documents</h2>
          <p className="muted">Uploads and deletions are disabled in the static GitHub Pages demo.</p>
        </div>
      </div>
      <p className="notice notice--demo">
        This showcase has no backend, database, or admin key. It only replays recorded answers and
        shows a snapshot of the {documents.length} sample documents.
      </p>
      <p className="muted">
        To upload or delete PDF/TXT files, run the full stack locally with the{' '}
        <code>X-Admin-Key</code> header, or deploy the backend and set{' '}
        <code>VITE_API_BASE_URL</code> for a live frontend build. See the repository README and{' '}
        <code>docs/DEPLOYMENT.md</code>.
      </p>
    </section>
  );
}

function LiveAdminView({ documents, onChanged }: AdminViewProps) {
  const [adminKey, setAdminKey] = useState(readStoredKey);
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [message, setMessage] = useState<{ kind: 'success' | 'error'; text: string } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  function handleKeyChange(event: ChangeEvent<HTMLInputElement>) {
    const value = event.target.value;
    setAdminKey(value);
    storeKey(value);
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    setMessage(null);
    setFile(event.target.files?.[0] ?? null);
  }

  async function handleUpload(event: FormEvent) {
    event.preventDefault();
    if (!file) {
      setMessage({ kind: 'error', text: 'Choose a PDF or TXT file first.' });
      return;
    }
    if (!/\.(pdf|txt)$/i.test(file.name)) {
      setMessage({ kind: 'error', text: 'Only .pdf and .txt files are accepted.' });
      return;
    }
    if (!adminKey.trim()) {
      setMessage({ kind: 'error', text: 'Enter the admin key before uploading.' });
      return;
    }
    setUploading(true);
    setMessage(null);
    try {
      const document = await uploadDocument(file, adminKey.trim());
      setMessage({
        kind: 'success',
        text: `Uploaded "${document.filename}" — ${document.page_count} page(s), ${document.chunk_count} chunk(s)${
          document.flagged_chunks > 0 ? `, ${document.flagged_chunks} flagged passage(s)` : ''
        }.`,
      });
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
      await onChanged();
    } catch (error) {
      setMessage({
        kind: 'error',
        text: error instanceof Error ? error.message : 'Upload failed.',
      });
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(document: DocumentItem) {
    if (!adminKey.trim()) {
      setMessage({ kind: 'error', text: 'Enter the admin key before deleting.' });
      return;
    }
    setDeletingId(document.id);
    setMessage(null);
    try {
      await deleteDocument(document.id, adminKey.trim());
      setMessage({ kind: 'success', text: `Deleted "${document.filename}".` });
      setConfirmId(null);
      await onChanged();
    } catch (error) {
      setMessage({
        kind: 'error',
        text: error instanceof Error ? error.message : 'Delete failed.',
      });
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <section className="panel" aria-label="Admin">
      <div className="panel__header">
        <div>
          <h2>Admin: manage documents</h2>
          <p className="muted">
            Uploads and deletions require the <code>X-Admin-Key</code> header. The key stays in this
            browser tab's session storage and is never written to the app's database.
          </p>
        </div>
      </div>

      <div className="admin-key">
        <label htmlFor="admin-key">Admin key</label>
        <input
          id="admin-key"
          type="password"
          value={adminKey}
          onChange={handleKeyChange}
          placeholder="Enter ADMIN_API_KEY"
          autoComplete="off"
          spellCheck={false}
        />
      </div>

      {message && (
        <p
          className={`notice ${message.kind === 'success' ? 'notice--success' : 'notice--error'}`}
          role={message.kind === 'error' ? 'alert' : 'status'}
        >
          {message.text}
        </p>
      )}

      <form className="upload-form" onSubmit={handleUpload}>
        <div className="upload-form__field">
          <label htmlFor="doc-file">Upload a document</label>
          <input
            id="doc-file"
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,application/pdf,text/plain"
            onChange={handleFileChange}
          />
          <p className="muted small">
            PDF or plain-text UTF-8, up to 10 MB (default server limit). Scanned image-only PDFs are
            rejected because there is no OCR. Duplicate files are ignored with a 409 response.
          </p>
        </div>
        <button type="submit" className="btn btn--primary" disabled={uploading || !file}>
          {uploading ? 'Uploading & indexing…' : 'Upload'}
        </button>
      </form>

      <h3 className="admin-subtitle">Manage indexed documents</h3>
      {documents.length === 0 ? (
        <p className="notice">No documents yet.</p>
      ) : (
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
                    {doc.chunk_count === 1 ? '' : 's'} · {formatBytes(doc.size_bytes)}
                  </p>
                </div>
              </div>
              <div className="doc-card__actions">
                {confirmId === doc.id ? (
                  <>
                    <button
                      type="button"
                      className="btn btn--danger btn--small"
                      onClick={() => void handleDelete(doc)}
                      disabled={deletingId === doc.id}
                    >
                      {deletingId === doc.id ? 'Deleting…' : 'Confirm delete'}
                    </button>
                    <button
                      type="button"
                      className="btn btn--ghost btn--small"
                      onClick={() => setConfirmId(null)}
                      disabled={deletingId === doc.id}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn btn--ghost btn--small"
                    onClick={() => {
                      setMessage(null);
                      setConfirmId(doc.id);
                    }}
                  >
                    Delete
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
