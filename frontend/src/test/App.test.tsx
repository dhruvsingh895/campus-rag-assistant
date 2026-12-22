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
  documents: 8,
  provider: 'ollama',
  llm_model: 'qwen3:4b',
  embed_model: 'nomic-embed-text',
  retrieval_mode: 'dense',
  rerank_enabled: false,
};

const DOCUMENTS = [
  {
    id: '33333333-3333-3333-3333-333333333333',
    filename: 'attendance_and_grading_policy.pdf',
    content_type: 'application/pdf',
    size_bytes: 18432,
    page_count: 4,
    chunk_count: 4,
    flagged_chunks: 0,
    status: 'ready',
    created_at: '2026-12-22T08:00:00Z',
  },
  {
    id: '44444444-4444-4444-4444-444444444444',
    filename: 'it_services_and_ai_tools.txt',
    content_type: 'text/plain',
    size_bytes: 3900,
    page_count: 1,
    chunk_count: 2,
    flagged_chunks: 1,
    status: 'ready',
    created_at: '2026-12-22T08:00:00Z',
  },
];

const ASK_RESPONSE = {
  query_id: '55555555-5555-5555-5555-555555555555',
  question: 'What is the minimum attendance requirement?',
  answer: 'Students must attend at least 80% of scheduled classes [1].',
  answerable: true,
  refused: false,
  sources: [
    {
      index: 1,
      chunk_id: 1,
      document_id: '33333333-3333-3333-3333-333333333333',
      filename: 'attendance_and_grading_policy.pdf',
      page: 1,
      passage: 'Students must attend at least 80% of scheduled classes in every course.',
      quote: 'Students must attend at least 80% of scheduled classes',
      score: 0.71,
    },
  ],
  model: 'qwen3:4b',
  provider: 'ollama',
  retrieval_mode: 'dense',
  latency_ms: 1000,
  retrieval_ms: 100,
  generation_ms: 900,
  usage: { prompt_tokens: 1500, completion_tokens: 30 },
};

describe('App', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    window.sessionStorage.clear();
  });

  it('loads health and documents, then answers a question with citations', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/api/health') return jsonResponse(HEALTH);
      if (url === '/api/documents' && (!init?.method || init.method === 'GET')) {
        return jsonResponse(DOCUMENTS);
      }
      if (url === '/api/ask' && init?.method === 'POST') return jsonResponse(ASK_RESPONSE);
      if (url === '/api/feedback' && init?.method === 'POST') {
        return jsonResponse(
          {
            id: 'f1',
            query_id: ASK_RESPONSE.query_id,
            helpful: true,
            comment: null,
            created_at: '2026-12-22T08:01:00Z',
          },
          201,
        );
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    expect(screen.getByRole('heading', { name: 'Campus RAG Assistant' })).toBeTruthy();
    await waitFor(() => expect(screen.getByText('API online')).toBeTruthy());
    expect(screen.getByText(/ollama · qwen3:4b · dense · 8 docs/)).toBeTruthy();

    // Documents tab lists files and flags the poisoned passage.
    fireEvent.click(screen.getByRole('tab', { name: /Documents/ }));
    expect(await screen.findByText('attendance_and_grading_policy.pdf')).toBeTruthy();
    expect(screen.getByText('1 flagged passage')).toBeTruthy();

    // Ask tab: submit a question and render the grounded answer.
    fireEvent.click(screen.getByRole('tab', { name: 'Ask' }));
    const input = screen.getByLabelText('Your question');
    fireEvent.change(input, { target: { value: 'What is the minimum attendance requirement?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

    await waitFor(() =>
      expect(document.querySelector('.answer-text')?.textContent).toContain(
        'Students must attend at least 80%',
      ),
    );
    expect(screen.getByRole('button', { name: 'Show source 1' })).toBeTruthy();
    expect(screen.getByRole('heading', { name: 'Sources (1)' })).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Helpful' }));
    expect(await screen.findByText('Thank you for your feedback.')).toBeTruthy();
  });

  it('shows the refusal state for unanswerable questions', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === '/api/health') return jsonResponse({ ...HEALTH, documents: 0 });
      if (url === '/api/documents') return jsonResponse([]);
      if (url === '/api/ask' && init?.method === 'POST') {
        return jsonResponse({
          ...ASK_RESPONSE,
          question: 'What is the parking fee?',
          answer: "I couldn't find this in the documents.",
          answerable: false,
          refused: true,
          sources: [],
        });
      }
      return jsonResponse({ detail: 'Not found' }, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await screen.findByText(/No documents are indexed yet/);

    fireEvent.change(screen.getByLabelText('Your question'), {
      target: { value: 'What is the parking fee?' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

    expect(await screen.findByText("I couldn't find this in the documents.")).toBeTruthy();
    expect(screen.getByText('Not found in the uploaded documents')).toBeTruthy();
  });
});
