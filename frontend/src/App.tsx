import { useCallback, useEffect, useState } from 'react';
import { DEMO_MODE, getHealth, listDocuments } from './api';
import { AskView } from './components/AskView';
import { DocumentsView } from './components/DocumentsView';
import { HealthBadge } from './components/HealthBadge';
import { ManageView } from './components/ManageView';
import type { DocumentItem, Health } from './types';

type Tab = 'ask' | 'documents' | 'manage';

export default function App() {
  const [tab, setTab] = useState<Tab>('ask');
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState<string | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      const result = await getHealth();
      setHealth(result);
      setHealthError(null);
    } catch (error) {
      setHealth(null);
      setHealthError(error instanceof Error ? error.message : 'Backend unreachable');
    }
  }, []);

  const loadDocuments = useCallback(async () => {
    setDocsLoading(true);
    try {
      const result = await listDocuments();
      setDocuments(result);
      setDocsError(null);
    } catch (error) {
      setDocsError(error instanceof Error ? error.message : 'Could not load documents.');
    } finally {
      setDocsLoading(false);
    }
  }, []);

  const refreshAll = useCallback(async () => {
    await Promise.all([loadHealth(), loadDocuments()]);
  }, [loadHealth, loadDocuments]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar__inner">
          <div className="brand">
            <span className="brand__mark" aria-hidden="true">
              §
            </span>
            <div>
              <h1 className="brand__title">Campus RAG Assistant</h1>
              <p className="brand__subtitle">Citation-first answers from university rules &amp; syllabi</p>
            </div>
          </div>
          <HealthBadge health={health} error={healthError} />
        </div>
        <nav className="tabs" aria-label="Sections">
          <div className="tabs__inner" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'ask'}
              className={`tab${tab === 'ask' ? ' tab--active' : ''}`}
              onClick={() => setTab('ask')}
            >
              Ask
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'documents'}
              className={`tab${tab === 'documents' ? ' tab--active' : ''}`}
              onClick={() => {
                setTab('documents');
                void loadDocuments();
              }}
            >
              Documents <span className="tab__count">{documents.length}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'manage'}
              className={`tab${tab === 'manage' ? ' tab--active' : ''}`}
              onClick={() => setTab('manage')}
            >
              Manage
            </button>
          </div>
        </nav>
      </header>

      {DEMO_MODE && (
        <div className="demo-banner" role="note">
          <div className="demo-banner__inner">
            <strong>Static demo · GitHub Pages</strong>
            <span>
              No backend or LLM runs on this page. The recorded samples replay real responses recorded
              on 22 Dec 2026 from the local Ollama stack (<code>qwen3:4b</code> +{' '}
              <code>nomic-embed-text</code>). You can also upload a PDF, DOCX, or text file to search
              privately in your browser with a transparent extractive preview. Server-side uploads,
              deletes, and feedback are disabled.
            </span>
          </div>
        </div>
      )}

      <main className="main">
        {tab === 'ask' && (
          <AskView documents={documents} onDocumentsChanged={refreshAll} />
        )}
        {tab === 'documents' && (
          <DocumentsView
            documents={documents}
            loading={docsLoading}
            error={docsError}
            onRefresh={() => void refreshAll()}
          />
        )}
        {tab === 'manage' && <ManageView documents={documents} onChanged={refreshAll} />}
      </main>

      <footer className="footer">
        {DEMO_MODE ? (
          <p>
            Static showcase: recorded answers and a document snapshot from the fictional Northbridge
            University sample corpus. No live model or database runs on this page.
          </p>
        ) : (
          <p>
            Answers are grounded only in the uploaded documents and refuse when the answer is missing.
            The bundled sample corpus describes the fictional Northbridge University.
          </p>
        )}
      </footer>
    </div>
  );
}
