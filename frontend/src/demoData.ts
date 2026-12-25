import {
  DEMO_DOCUMENTS,
  DEMO_HEALTH,
  DEMO_RECORDED_AT,
  DEMO_RECORDED_ENTRIES,
  type DemoRecordedEntry,
} from './demoData.generated';
import type { AskResponse } from './types';

export { DEMO_DOCUMENTS, DEMO_HEALTH, DEMO_RECORDED_AT, DEMO_RECORDED_ENTRIES };
export type { DemoRecordedEntry };

/**
 * The first four questions are the regular suggested chips; the fifth is a recorded
 * refusal so visitors can see the exact not-found behavior on GitHub Pages.
 */
export const DEMO_SUGGESTED_QUESTIONS = [
  'What is the minimum attendance requirement for each course?',
  'Are final examinations open-book?',
  'If my course syllabus does not mention AI tools, am I allowed to use a chatbot for my essay?',
  'How much does an official transcript cost?',
  'How much is a semester pass for the campus shuttle bus?',
];

export function normalizeDemoQuestion(question: string): string {
  return question
    .trim()
    .replace(/\s+/g, ' ')
    .replace(/[?.!]+$/, '')
    .toLowerCase();
}

const RECORDED_BY_QUESTION = new Map(
  DEMO_RECORDED_ENTRIES.map((entry) => [normalizeDemoQuestion(entry.response.question), entry]),
);

/** Return a copy of the recorded response for an exact recorded question, or null. */
export function findDemoAnswer(question: string): AskResponse | null {
  const entry = RECORDED_BY_QUESTION.get(normalizeDemoQuestion(question));
  if (!entry) return null;
  return { ...entry.response, question: question.trim().replace(/\s+/g, ' ') };
}
