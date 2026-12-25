import { describe, expect, it } from 'vitest';
import {
  DEMO_DOCUMENTS,
  DEMO_HEALTH,
  DEMO_RECORDED_ENTRIES,
  DEMO_SUGGESTED_QUESTIONS,
  findDemoAnswer,
  normalizeDemoQuestion,
} from '../demoData';

const REFUSAL = "I couldn't find this in the documents.";

describe('recorded demo data', () => {
  it('contains a consistent snapshot of the 8-document corpus', () => {
    expect(DEMO_HEALTH.status).toBe('static-demo');
    expect(DEMO_HEALTH.documents).toBe(8);
    expect(DEMO_DOCUMENTS).toHaveLength(8);
    expect(DEMO_DOCUMENTS.reduce((total, doc) => total + doc.chunk_count, 0)).toBe(40);
    const itDoc = DEMO_DOCUMENTS.find((doc) => doc.filename === 'it_services_and_ai_tools.txt');
    expect(itDoc?.flagged_chunks).toBe(2);
    expect(DEMO_RECORDED_ENTRIES.length).toBeGreaterThanOrEqual(10);
  });

  it('maps every suggested question to a recorded answer', () => {
    for (const question of DEMO_SUGGESTED_QUESTIONS) {
      const answer = findDemoAnswer(question);
      expect(answer, `missing recorded answer for: ${question}`).not.toBeNull();
    }
    expect(findDemoAnswer('How much is a semester pass for the campus shuttle bus?')?.refused).toBe(
      true,
    );
    expect(findDemoAnswer('What is the minimum attendance requirement for each course?')?.refused).toBe(
      false,
    );
  });

  it('keeps answers, markers, sources, quotes, and passages consistent', () => {
    const filenames = new Set(DEMO_DOCUMENTS.map((doc) => doc.filename));
    let refusedCount = 0;
    for (const { response } of DEMO_RECORDED_ENTRIES) {
      if (response.refused) {
        refusedCount += 1;
        expect(response.answerable).toBe(false);
        expect(response.answer).toBe(REFUSAL);
        expect(response.sources).toEqual([]);
        continue;
      }
      expect(response.answerable).toBe(true);
      expect(response.answer).not.toBe(REFUSAL);
      expect(response.sources.length).toBeGreaterThan(0);
      const markers = new Set(
        Array.from(response.answer.matchAll(/\[(\d+)\]/g), (match) => Number(match[1])),
      );
      expect(new Set(response.sources.map((source) => source.index))).toEqual(markers);
      for (const source of response.sources) {
        expect(filenames.has(source.filename)).toBe(true);
        expect(source.page).toBeGreaterThanOrEqual(1);
        expect(source.quote.length).toBeGreaterThanOrEqual(8);
        expect(source.passage).toContain(source.quote);
        expect(source.score).toBeGreaterThan(0);
        expect(source.score).toBeLessThanOrEqual(1);
      }
    }
    expect(refusedCount).toBe(2);
  });

  it('matches recorded questions case-insensitively with collapsed whitespace', () => {
    expect(normalizeDemoQuestion('  Are   FINAL examinations open-book? ')).toBe(
      'are final examinations open-book',
    );
    const answer = findDemoAnswer('  are final   examinations open-book ');
    expect(answer?.answer).toBe(
      'Final examinations are closed-book unless the course syllabus states otherwise [1].',
    );
    expect(answer?.question).toBe('are final examinations open-book');
    expect(findDemoAnswer('What is the parking permit fee?')).toBeNull();
  });
});
