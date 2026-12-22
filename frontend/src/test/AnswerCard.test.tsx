import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { AnswerCard } from '../components/AnswerCard';
import type { AskResponse } from '../types';

const REFUSAL = "I couldn't find this in the documents.";

function makeResponse(overrides: Partial<AskResponse> = {}): AskResponse {
  return {
    query_id: '11111111-1111-1111-1111-111111111111',
    question: 'What is the minimum attendance requirement?',
    answer: 'Students must attend at least 80% of scheduled classes [1].',
    answerable: true,
    refused: false,
    sources: [
      {
        index: 1,
        chunk_id: 7,
        document_id: '22222222-2222-2222-2222-222222222222',
        filename: 'attendance_and_grading_policy.pdf',
        page: 1,
        passage: 'Students must attend at least 80% of scheduled classes in every course.',
        quote: 'Students must attend at least 80% of scheduled classes',
        score: 0.6432,
      },
    ],
    model: 'qwen3:4b',
    provider: 'ollama',
    retrieval_mode: 'dense',
    latency_ms: 8200,
    retrieval_ms: 400,
    generation_ms: 7800,
    usage: { prompt_tokens: 2100, completion_tokens: 42 },
    ...overrides,
  };
}

describe('AnswerCard', () => {
  it('renders the answer, clickable citations and source details', () => {
    const { container } = render(
      <AnswerCard turnId="turn-1" response={makeResponse()} onFeedback={vi.fn()} />,
    );

    expect(container.querySelector('.answer-text')?.textContent).toBe(
      'Students must attend at least 80% of scheduled classes [1].',
    );
    expect(screen.getByRole('heading', { name: 'Sources (1)' })).toBeTruthy();
    expect(screen.getByText('attendance_and_grading_policy.pdf')).toBeTruthy();
    expect(screen.getByText(/Page 1/)).toBeTruthy();
    expect(container.querySelector('.source-card__quote')?.textContent).toBe(
      'Students must attend at least 80% of scheduled classes',
    );
    expect(container.querySelector('.source-card__passage p')?.textContent).toBe(
      'Students must attend at least 80% of scheduled classes in every course.',
    );

    const citation = screen.getByRole('button', { name: 'Show source 1' });
    expect(citation.getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(citation);
    expect(citation.getAttribute('aria-pressed')).toBe('true');
  });

  it('shows the exact refusal message and hides sources for refusals', () => {
    render(
      <AnswerCard
        turnId="turn-2"
        response={makeResponse({
          answer: REFUSAL,
          answerable: false,
          refused: true,
          sources: [],
        })}
        onFeedback={vi.fn()}
      />,
    );

    expect(screen.getByText(REFUSAL)).toBeTruthy();
    expect(screen.getByText('Not found in the uploaded documents')).toBeTruthy();
    expect(screen.queryByRole('heading', { name: /Sources/ })).toBeNull();
  });

  it('sends helpful votes and optional comments through onFeedback', async () => {
    const onFeedback = vi.fn().mockResolvedValue({
      id: 'f1',
      query_id: '11111111-1111-1111-1111-111111111111',
      helpful: true,
      comment: null,
      created_at: '2026-12-22T00:00:00Z',
    });
    render(<AnswerCard turnId="turn-3" response={makeResponse()} onFeedback={onFeedback} />);

    fireEvent.click(screen.getByRole('button', { name: 'Helpful' }));
    await waitFor(() => expect(onFeedback).toHaveBeenCalledTimes(1));
    expect(onFeedback).toHaveBeenLastCalledWith(
      '11111111-1111-1111-1111-111111111111',
      true,
      undefined,
    );
    expect(await screen.findByText('Thank you for your feedback.')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Add a comment' }));
    fireEvent.change(screen.getByLabelText('Feedback comment'), {
      target: { value: 'Clear and cited.' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Send comment' }));

    await waitFor(() => expect(onFeedback).toHaveBeenCalledTimes(2));
    expect(onFeedback).toHaveBeenLastCalledWith(
      '11111111-1111-1111-1111-111111111111',
      true,
      'Clear and cited.',
    );
  });

  it('shows an error when feedback cannot be saved', async () => {
    const onFeedback = vi.fn().mockRejectedValue(new Error('Too many requests.'));
    render(<AnswerCard turnId="turn-4" response={makeResponse()} onFeedback={onFeedback} />);

    fireEvent.click(screen.getByRole('button', { name: 'Not helpful' }));
    expect(await screen.findByText('Too many requests.')).toBeTruthy();
  });
});
