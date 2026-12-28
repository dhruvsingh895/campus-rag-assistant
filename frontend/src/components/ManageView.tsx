import { useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import { DEMO_MODE, deleteDocument, uploadDocument } from '../api';
import { documentKind, formatBytes } from '../format';
import {
  ACCEPT_ATTRIBUTE,
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  SUPPORTED_TYPES_LABEL,
  isSupportedUploadName,
} from '../uploadSupport';
import type { DocumentItem } from '../types';

interface ManageViewProps {
  documents: DocumentItem[];
  onChanged: () => Promise<void> | void;
}

export function ManageView(props: ManageViewProps) {
  return DEMO_MODE ? <DemoManageView documents={props.documents} /> : <LiveManageView {...props} />;
}

function DemoManageView({ documents }: { documents: DocumentItem[] }) {
  return (
    <section className="panel" aria-label="Manage documents">
      <div className="panel__header">
        <div>
          <h2>Manage documents</h2>
          <p className="muted">Uploads and deletions are disabled in the static GitHub Pages demo.</p>
        </div>
      </div>
      <p className="notice notice--demo">
        This showcase has no backend or database. It only replays recorded answers and shows a
        snapshot of the {documents.length} sample documents.
      </p>
      <p className="muted">
        To ask questions about your own PDF, DOCX, or text file on this static page, use the{' '}
        <strong>Ask about your own file</strong> box on the <strong>Ask</strong> tab: it parses and
        searches the file only in your browser (extractive preview, no LLM). To upload files to the
        shared live index, run the full stack locally, or deploy the backend and set{' '}
        <code>VITE_API_BASE_URL</code> for a live frontend build. See the repository README and{' '}
        <code>docs/DEPLOYMENT.md</code>.
      </p>
    </section>
  );
}

function LiveManageView({ documents, onChanged }: ManageViewProps) {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [message, setMessage] = useState<{ kind: 'success' | 'error'; text: string } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    setMessage(null);
    setFile(event.target.files?.[0] ?? null);
  }

  async function handleUpload(event: FormEvent) {
    event.preventDefault();
    if (!file) {
      setMessage({ kind: 'error', text: 'Choose a file first.' });
      return;
    }
    if (!isSupportedUploadName(file.name)) {
      setMessage({ kind: 'error', text: `Only ${SUPPORTED_TYPES_LABEL} files are accepted.` });
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setMessage({
        kind: 'error',
        text: `File is too large. The maximum size is ${MAX_UPLOAD_MB} MB.`,
      });
      return;
    }
    setUploading(true);
    setMessage(null);
    try {
      const document = await uploadDocument(file);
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
    setDeletingId(document.id);
    setMessage(null);
    try {
      await deleteDocument(document.id);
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
    <section className="panel" aria-label="Manage documents">
      <div className="panel__header">
        <div>
          <h2>Manage documents</h2>
          <p className="muted">
            Upload or delete documents in the shared index. No sign-in or key is required; everyone
            who opens this site can add and remove files.
          </p>
        </div>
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
            accept={ACCEPT_ATTRIBUTE}
            onChange={handleFileChange}
          />
          <p className="muted small">
            {SUPPORTED_TYPES_LABEL} (UTF-8 text for text formats), up to {MAX_UPLOAD_MB} MB (default
            server limit).
            Scanned image-only PDFs are rejected because there is no OCR. DOCX and text files are
            indexed as page 1. Duplicate files are ignored with a 409 response.
          </p>
        </div>
        <button type="submit" className="btn btn--primary" disabled={uploading || !file}>
          {uploading ? 'Uploading & indexing…' : 'Upload'}
        </button>
      </form>

      <h3 className="manage-subtitle">Manage indexed documents</h3>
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
