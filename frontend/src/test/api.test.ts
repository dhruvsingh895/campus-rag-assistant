import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  apiRequest,
  askQuestion,
  deleteDocument,
  extractErrorMessage,
  submitFeedback,
  uploadDocument,
} from '../api';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('extractErrorMessage', () => {
  it('returns a string detail as-is', () => {
    expect(extractErrorMessage({ detail: 'Document not found.' }, 404)).toBe('Document not found.');
  });

  it('joins FastAPI validation messages', () => {
    const payload = {
      detail: [
        { loc: ['body', 'question'], msg: 'String should have at least 2 characters' },
        { loc: ['body', 'question'], msg: 'Value error' },
      ],
    };
    expect(extractErrorMessage(payload, 422)).toBe(
      'String should have at least 2 characters Value error',
    );
  });

  it('falls back to status-specific messages', () => {
    expect(extractErrorMessage(null, 429)).toMatch(/Too many requests/);
    expect(extractErrorMessage({}, 401)).toMatch(/not allowed/i);
    expect(extractErrorMessage('nope', 418)).toBe('Request failed with status 418.');
  });
});

describe('api client', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('posts questions as JSON to /api/ask', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ query_id: 'q1', answer: 'Yes [1].', refused: false, sources: [] }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const result = await askQuestion('Are exams open-book?');

    expect(result.answer).toBe('Yes [1].');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/ask');
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
    expect(JSON.parse(String(init.body))).toEqual({ question: 'Are exams open-book?' });
  });

  it('includes document_id when asking about a scoped document', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ query_id: 'q2', answer: 'Due 15 May [1].', refused: false, sources: [] }),
    );
    vi.stubGlobal('fetch', fetchMock);

    await askQuestion('When is the project due?', { documentId: 'doc-123' });

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/ask');
    expect(JSON.parse(String(init.body))).toEqual({
      question: 'When is the project due?',
      document_id: 'doc-123',
    });
  });

  it('throws ApiError with the server detail on failure', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ detail: 'Unknown query_id. Ask a question first.' }, 404)),
    );

    await expect(
      submitFeedback({ query_id: 'missing', helpful: true }),
    ).rejects.toMatchObject({
      name: 'ApiError',
      status: 404,
      message: 'Unknown query_id. Ask a question first.',
    });
  });

  it('wraps network failures in a friendly ApiError', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));

    await expect(apiRequest('/api/health')).rejects.toMatchObject({
      status: 0,
      message: expect.stringMatching(/Could not reach the server/),
    });
  });

  it('uploads FormData without requiring any auth header', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(jsonResponse({ id: 'd1', filename: 'notes.docx' }, 201));
    vi.stubGlobal('fetch', fetchMock);
    const file = new File(['PK\x03\x04'], 'notes.docx', {
      type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    });

    const document = await uploadDocument(file);

    expect(document.filename).toBe('notes.docx');
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/documents');
    expect(init.method).toBe('POST');
    expect(init.headers).toBeUndefined();
    expect(init.body).toBeInstanceOf(FormData);
    const uploaded = (init.body as FormData).get('file') as File;
    expect(uploaded.name).toBe('notes.docx');
  });

  it('handles 204 No Content for public deletes', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(deleteDocument('doc-1')).resolves.toBeUndefined();
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/documents/doc-1');
    expect(init.method).toBe('DELETE');
    expect(init.headers).toBeUndefined();
  });

  it('reports status 0 for unreachable servers as ApiError', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('ECONNREFUSED')));
    await expect(apiRequest('/api/ask', { method: 'POST' })).rejects.toBeInstanceOf(ApiError);
  });
});
