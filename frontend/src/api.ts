import { DEMO_DOCUMENTS, DEMO_HEALTH, findDemoAnswer } from './demoData';
import type {
  AskResponse,
  DocumentItem,
  FeedbackPayload,
  FeedbackResponse,
  Health,
} from './types';

/** Optional absolute API origin for split deployments (e.g. Vercel + Render). Empty = same origin. */
export const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '');

/**
 * Build-time switch for the GitHub Pages showcase. When true, no network requests are made:
 * health/documents come from a recorded snapshot, recorded questions replay real answers,
 * and everything that needs a live backend is disabled with an explicit notice.
 */
export const DEMO_MODE = (import.meta.env.VITE_DEMO_MODE ?? '').toLowerCase() === 'true';

export const DEMO_LIVE_DISABLED_MESSAGE =
  'This GitHub Pages showcase has no backend or LLM. Only the recorded sample questions can be answered here, or upload a PDF/TXT above for a browser-only extractive preview. Run the full stack locally for live questions.';

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/** Raised when a feature that needs the live backend is used in static demo mode. */
export class DemoModeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'DemoModeError';
  }
}

function fallbackMessage(status: number): string {
  if (status === 401 || status === 403) return 'The admin key is missing or incorrect.';
  if (status === 404) return 'The requested item was not found.';
  if (status === 413) return 'The file is too large for the server to accept.';
  if (status === 429) return 'Too many requests. Please wait a moment and try again.';
  if (status === 503) return 'The service is temporarily unavailable. Please try again shortly.';
  if (status >= 500) return 'The server hit an unexpected error. Please try again.';
  return `Request failed with status ${status}.`;
}

/** Pull a human-readable message out of FastAPI's error payloads. */
export function extractErrorMessage(payload: unknown, status: number): string {
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const detail = (payload as { detail?: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) =>
          item && typeof item === 'object' && 'msg' in item ? String((item as { msg: unknown }).msg) : '',
        )
        .filter(Boolean);
      if (messages.length) return messages.join(' ');
    }
  }
  return fallbackMessage(status);
}

export async function apiRequest<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, 'Could not reach the server. Check that the API is running and try again.');
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const raw = await response.text();
  let payload: unknown = null;
  if (raw) {
    try {
      payload = JSON.parse(raw);
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    throw new ApiError(response.status, extractErrorMessage(payload, response.status));
  }
  return payload as T;
}

export function getHealth(): Promise<Health> {
  if (DEMO_MODE) return Promise.resolve({ ...DEMO_HEALTH });
  return apiRequest<Health>('/api/health');
}

export function listDocuments(): Promise<DocumentItem[]> {
  if (DEMO_MODE) return Promise.resolve(DEMO_DOCUMENTS.map((document) => ({ ...document })));
  return apiRequest<DocumentItem[]>('/api/documents');
}

export interface AskOptions {
  /** Optional indexed document to restrict retrieval to (live backend only). */
  documentId?: string | null;
}

export function askQuestion(question: string, options: AskOptions = {}): Promise<AskResponse> {
  if (DEMO_MODE) {
    const recorded = findDemoAnswer(question);
    if (!recorded) return Promise.reject(new DemoModeError(DEMO_LIVE_DISABLED_MESSAGE));
    return Promise.resolve(recorded);
  }
  const body: { question: string; document_id?: string } = { question };
  if (options.documentId) body.document_id = options.documentId;
  return apiRequest<AskResponse>('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export function submitFeedback(payload: FeedbackPayload): Promise<FeedbackResponse> {
  if (DEMO_MODE) {
    return Promise.reject(new DemoModeError('Feedback is not saved in the static demo.'));
  }
  return apiRequest<FeedbackResponse>('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function uploadDocument(file: File, adminKey: string): Promise<DocumentItem> {
  if (DEMO_MODE) {
    return Promise.reject(new DemoModeError('Uploads are disabled in the static demo.'));
  }
  const form = new FormData();
  form.append('file', file);
  return apiRequest<DocumentItem>('/api/documents', {
    method: 'POST',
    headers: { 'X-Admin-Key': adminKey },
    body: form,
  });
}

export function deleteDocument(documentId: string, adminKey: string): Promise<void> {
  if (DEMO_MODE) {
    return Promise.reject(new DemoModeError('Deletions are disabled in the static demo.'));
  }
  return apiRequest<void>(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
    headers: { 'X-Admin-Key': adminKey },
  });
}
