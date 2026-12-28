import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from '../App';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const HEALTH = {
  status: 'ok',
  database: 'ok',
  documents: 1,
  provider: 'ollama',
  llm_model: 'qwen3:4b',
  embed_model: 'nomic-embed-text',
  retrieval_mode: 'dense',
  rerank_enabled: false,
};

const EXISTING_DOC = {
  id: '33333333-3333-3333-3333-333333333333',
  filename: 'existing_policy.pdf',
  content_type: 'application/pdf',
  size_bytes: 18432,
  page_count: 4,
  chunk_count: 4,
  flagged_chunks: 0,
  status: 'ready',
  created_at: '2026-12-22T08:00:00Z',
};

const UPLOADED_DOC = {
  id: '77777777-7777-7777-7777-777777777777',
  filename: 'syllabus.docx',
  content_type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  size_bytes: 2048,
  page_count: 2,
  chunk_count: 3,
  flagged_chunks: 1,
  status: 'ready',
  created_at: '2026-12-25T10:00:00Z',
};

const ASK_RESPONSE = {
  query_id: '55555555-5555-5555-5555-555555555555',
  question: 'When is the final project due?',
  answer: 'The final project is due on 15 May [1].',
  answerable: true,
  refused: false,
  sources: [
    {
      index: 1,
      chunk_id: 42,
      document_id: UPLOADED_DOC.id,
      filename: 'syllabus.docx',
      page: 2,
      passage: 'The final project is due on 15 May. Late submissions lose 10% per day.',
      quote: 'The final project is due on 15 May.',
      score: 0.8123,
    },
  ],
  model: 'qwen3:4b',
  provider: 'ollama',
  retrieval_mode: 'dense',
  latency_ms: 1200,
  retrieval_ms: 120,
  generation_ms: 1080,
  usage: { prompt_tokens: 900, completion_tokens: 24 },
};

describe('live Ask-tab upload and document scoping', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    window.sessionStorage.clear();
  });

  it('uploads a DOCX without a key, scopes questions to it, and refreshes the document list', async () => {
    let uploaded = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url === '/api/health') {
        return jsonResponse({ ...HEALTH, documents: uploaded ? 2 : 1 });
      }
      if (url === '/api/documents' && method === 'GET') {
        return jsonResponse(uploaded ? [UPLOADED_DOC, EXISTING_DOC] : [EXISTING_DOC]);
      }
      if (url === '/api/documents' && method === 'POST') {
        uploaded = true;
        return jsonResponse(UPLOADED_DOC, 201);
      }
      if (url === '/api/ask' && method === 'POST') {
        return jsonResponse(ASK_RESPONSE);
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await waitFor(() => expect(screen.getByText('API online')).toBeTruthy());

    const file = new File(['PK\x03\x04 fake'], 'syllabus.docx', {
      type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    });
    expect(document.querySelector('input[type="password"]')).toBeNull();
    fireEvent.change(screen.getByLabelText('Upload a file to ask about'), {
      target: { files: [file] },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Upload & ask about it' }));

    expect(
      await screen.findByText(/Uploaded "syllabus\.docx" \(2 pages, 3 chunks, 1 flagged passage\(s\)\)/),
    ).toBeTruthy();
    const scope = screen.getByLabelText('Document scope') as HTMLSelectElement;
    expect(scope.value).toBe(UPLOADED_DOC.id);
    expect(document.querySelector('.scope-pill')?.textContent).toContain('syllabus.docx');
    expect(screen.getByRole('tab', { name: /Documents/ }).textContent).toContain('2');

    const uploadCall = fetchMock.mock.calls.find(
      ([url, init]) => String(url) === '/api/documents' && init?.method === 'POST',
    );
    expect(uploadCall).toBeTruthy();
    const [, uploadInit] = uploadCall as [string, RequestInit];
    expect(uploadInit.headers).toBeUndefined();
    expect(uploadInit.body).toBeInstanceOf(FormData);
    expect(((uploadInit.body as FormData).get('file') as File).name).toBe('syllabus.docx');

    fireEvent.change(screen.getByLabelText('Your question'), {
      target: { value: 'When is the final project due?' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

    await waitFor(() =>
      expect(document.querySelector('.answer-text')?.textContent).toContain(
        'The final project is due on 15 May [1].',
      ),
    );
    expect(screen.getByRole('article', { name: 'Source 1: syllabus.docx, page 2' })).toBeTruthy();

    const askCall = fetchMock.mock.calls.find(
      ([url, init]) => String(url) === '/api/ask' && init?.method === 'POST',
    );
    expect(askCall).toBeTruthy();
    const [, askInit] = askCall as [string, RequestInit];
    expect(JSON.parse(String(askInit.body))).toEqual({
      question: 'When is the final project due?',
      document_id: UPLOADED_DOC.id,
    });

    // Switching scope back to all documents drops document_id from the next question.
    fireEvent.click(screen.getByRole('button', { name: 'Search all documents' }));
    fireEvent.change(screen.getByLabelText('Your question'), {
      target: { value: 'What is the attendance rule?' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.filter(([url]) => String(url) === '/api/ask').length,
      ).toBe(2),
    );
    const secondAsk = fetchMock.mock.calls.filter(
      ([url, init]) => String(url) === '/api/ask' && init?.method === 'POST',
    )[1] as [string, RequestInit];
    expect(JSON.parse(String(secondAsk[1].body))).toEqual({
      question: 'What is the attendance rule?',
    });
  });

  it('rejects unsupported files before uploading and needs no key input', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url === '/api/health') return jsonResponse(HEALTH);
      if (url === '/api/documents') return jsonResponse([EXISTING_DOC]);
      return jsonResponse({ detail: 'Not found' }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await waitFor(() => expect(screen.getByText('API online')).toBeTruthy());
    expect(document.querySelector('input[type="password"]')).toBeNull();

    fireEvent.change(screen.getByLabelText('Upload a file to ask about'), {
      target: { files: [new File(['MZ'], 'payload.exe')] },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Upload & ask about it' }));
    expect(
      await screen.findByText('Only PDF, DOCX, TXT, MD, CSV, JSON, or HTML files are accepted.'),
    ).toBeTruthy();

    expect(
      fetchMock.mock.calls.filter(([url, init]) => String(url) === '/api/documents' && init?.method === 'POST'),
    ).toHaveLength(0);
  });

  it('rejects oversized files on the Manage tab before uploading', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/api/health') return jsonResponse(HEALTH);
      if (url === '/api/documents' && (!init?.method || init.method === 'GET')) {
        return jsonResponse([EXISTING_DOC]);
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await waitFor(() => expect(screen.getByText('API online')).toBeTruthy());
    fireEvent.click(screen.getByRole('tab', { name: 'Manage' }));

    const oversized = new File(['x'], 'huge.pdf', { type: 'application/pdf' });
    Object.defineProperty(oversized, 'size', { value: 50 * 1024 * 1024 + 1 });
    fireEvent.change(screen.getByLabelText('Upload a document'), {
      target: { files: [oversized] },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Upload' }));

    expect(
      await screen.findByText('File is too large. The maximum size is 50 MB.'),
    ).toBeTruthy();
    expect(
      fetchMock.mock.calls.filter(
        ([url, init]) => String(url) === '/api/documents' && init?.method === 'POST',
      ),
    ).toHaveLength(0);
  });

  it('lets anyone upload and delete from the Manage tab without a key', async () => {
    let deleted = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url === '/api/health') return jsonResponse(HEALTH);
      if (url === '/api/documents' && method === 'GET') {
        return jsonResponse(deleted ? [] : [EXISTING_DOC]);
      }
      if (url === `/api/documents/${EXISTING_DOC.id}` && method === 'DELETE') {
        deleted = true;
        return new Response(null, { status: 204 });
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await waitFor(() => expect(screen.getByText('API online')).toBeTruthy());
    fireEvent.click(screen.getByRole('tab', { name: 'Manage' }));
    expect(screen.getByRole('heading', { name: 'Manage documents' })).toBeTruthy();
    expect(screen.queryByLabelText(/key/i)).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm delete' }));
    expect(await screen.findByText('Deleted "existing_policy.pdf".')).toBeTruthy();
    expect(screen.getByText('No documents yet.')).toBeTruthy();
    const deleteCall = fetchMock.mock.calls.find(
      ([url, init]) => String(url) === `/api/documents/${EXISTING_DOC.id}` && init?.method === 'DELETE',
    ) as [string, RequestInit];
    expect(deleteCall[1].headers).toBeUndefined();
  });
});
