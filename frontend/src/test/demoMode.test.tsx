import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.hoisted(() => {
  vi.stubEnv('VITE_DEMO_MODE', 'true');
});

import App from '../App';
import {
  DEMO_LIVE_DISABLED_MESSAGE,
  DEMO_MODE,
  DemoModeError,
  askQuestion,
  deleteDocument,
  getHealth,
  listDocuments,
  submitFeedback,
  uploadDocument,
} from '../api';

const REFUSAL = "I couldn't find this in the documents.";

describe('static demo mode', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    window.sessionStorage.clear();
  });

  it('uses snapshots and recorded answers without making network requests', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    expect(DEMO_MODE).toBe(true);

    const health = await getHealth();
    expect(health.status).toBe('static-demo');
    expect(health.documents).toBe(8);

    const documents = await listDocuments();
    expect(documents).toHaveLength(8);
    expect(documents.find((doc) => doc.filename === 'it_services_and_ai_tools.txt')?.flagged_chunks).toBe(2);

    const answer = await askQuestion('What is the minimum attendance requirement for each course?');
    expect(answer.refused).toBe(false);
    expect(answer.answer).toContain('80%');
    expect(answer.sources[0].filename).toBe('attendance_and_grading_policy.pdf');

    const refusal = await askQuestion('How much is a semester pass for the campus shuttle bus?');
    expect(refusal.refused).toBe(true);
    expect(refusal.answer).toBe(REFUSAL);
    expect(refusal.sources).toEqual([]);

    await expect(askQuestion('What is the parking permit fee?')).rejects.toMatchObject({
      name: 'DemoModeError',
      message: DEMO_LIVE_DISABLED_MESSAGE,
    });
    await expect(submitFeedback({ query_id: 'demo-q006', helpful: true })).rejects.toBeInstanceOf(
      DemoModeError,
    );
    await expect(uploadDocument(new File(['hello'], 'notes.txt'))).rejects.toBeInstanceOf(
      DemoModeError,
    );
    await expect(deleteDocument('doc-1')).rejects.toBeInstanceOf(DemoModeError);

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('renders recorded answers, refusals, and a clear notice for new questions', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    expect(await screen.findByText('Static demo')).toBeTruthy();
    expect(screen.getByText('Static demo · GitHub Pages')).toBeTruthy();
    expect(
      screen.getByText(/recorded · ollama · qwen3:4b · dense · 8 docs/),
    ).toBeTruthy();
    expect(screen.getByText(/recorded on 22 Dec 2026 from the local Ollama stack/)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'What is the minimum attendance requirement for each course?' }));

    await waitFor(() =>
      expect(document.querySelector('.answer-text')?.textContent).toContain(
        'Students must attend at least 80% of scheduled classes in every course [1].',
      ),
    );
    expect(screen.getByRole('heading', { name: 'Sources (1)' })).toBeTruthy();
    expect(screen.getByText('attendance_and_grading_policy.pdf')).toBeTruthy();
    expect(screen.getByText('recorded')).toBeTruthy();
    expect(screen.getByText('Feedback is disabled in this static demo.')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Helpful' })).toBeNull();

    fireEvent.click(
      screen.getByRole('button', { name: 'How much is a semester pass for the campus shuttle bus?' }),
    );
    expect(await screen.findByText(REFUSAL)).toBeTruthy();
    expect(screen.getByText('Not found in the uploaded documents')).toBeTruthy();
    expect(screen.getAllByText(REFUSAL)).toHaveLength(1);

    fireEvent.change(screen.getByLabelText('Your question'), {
      target: { value: 'What is the parking permit fee?' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

    expect(await screen.findByText('Static demo — live questions are disabled.')).toBeTruthy();
    expect(screen.getByText(DEMO_LIVE_DISABLED_MESSAGE)).toBeTruthy();
    // The static-demo notice is separate from the document-grounded refusal state.
    expect(screen.getAllByText(REFUSAL)).toHaveLength(1);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('answers questions about a locally uploaded TXT with browser-only citations and refusals', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await screen.findByText('Static demo');

    const file = new File(
      [
        'Library Services. The library is open from 08:00 to 22:00 on weekdays. Students may borrow up to five books for fourteen days. The campus is closed during the winter semester break.',
      ],
      'my_policy.txt',
      { type: 'text/plain' },
    );
    fireEvent.change(screen.getByLabelText('Choose a PDF, DOCX, or text file'), {
      target: { files: [file] },
    });

    expect(await screen.findByRole('heading', { name: 'Ask about my_policy.txt' })).toBeTruthy();
    expect(screen.getByText('Browser-only · extractive')).toBeTruthy();
    expect(
      screen.queryByRole('button', { name: 'What is the minimum attendance requirement for each course?' }),
    ).toBeNull();

    const input = screen.getByLabelText('Your question');
    fireEvent.change(input, { target: { value: 'How many books can I borrow from the library?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));

    expect(await screen.findByText('browser preview')).toBeTruthy();
    expect(screen.getByText('Browser-only preview: feedback is disabled.')).toBeTruthy();
    expect(screen.getByRole('heading', { name: 'Sources (1)' })).toBeTruthy();
    expect(
      screen.getByRole('article', { name: 'Source 1: my_policy.txt, page 1' }),
    ).toBeTruthy();
    expect(container.querySelector('.source-card__quote')?.textContent).toContain(
      'borrow up to five books',
    );
    expect(document.querySelector('.answer-text')?.textContent).toContain('borrow up to five books');
    expect(document.querySelector('.answer-text')?.textContent).toContain('[1]');

    fireEvent.change(input, { target: { value: 'What is the parking permit fee?' } });
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }));
    expect(await screen.findByText(REFUSAL)).toBeTruthy();
    expect(screen.getAllByText(REFUSAL)).toHaveLength(1);

    fireEvent.click(screen.getByRole('button', { name: 'Remove file' }));
    expect(await screen.findByRole('heading', { name: 'Explore the static RAG showcase' })).toBeTruthy();
    expect(
      screen.getByRole('button', { name: 'What is the minimum attendance requirement for each course?' }),
    ).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('shows the document snapshot and disables document changes in static mode', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    await screen.findByText('Static demo');

    fireEvent.click(screen.getByRole('tab', { name: /Documents/ }));
    expect(await screen.findByRole('heading', { name: 'Indexed documents (snapshot)' })).toBeTruthy();
    expect(screen.getByText(/Snapshot of the 8 documents indexed on 22 Dec 2026/)).toBeTruthy();
    expect(screen.getByText('it_services_and_ai_tools.txt')).toBeTruthy();
    expect(screen.getByText('2 flagged passages')).toBeTruthy();
    expect(screen.getByText('Static snapshot')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Refresh' })).toBeNull();

    fireEvent.click(screen.getByRole('tab', { name: 'Manage' }));
    expect(
      screen.getByText('Uploads and deletions are disabled in the static GitHub Pages demo.'),
    ).toBeTruthy();
    expect(screen.getByText(/no backend or database/)).toBeTruthy();
    expect(document.querySelector('input[type="password"]')).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
