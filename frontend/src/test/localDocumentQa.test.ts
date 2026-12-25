import { describe, expect, it } from 'vitest';
import {
  LOCAL_REFUSAL,
  MAX_LOCAL_FILE_BYTES,
  LocalFileError,
  answerFromLocalDocument,
  loadLocalDocument,
  type LocalDocument,
} from '../localDocumentQa';

const POLICY_TEXT = `Northbridge University Attendance Policy

Students must attend at least 80% of scheduled classes in every course. Students below 80% may be barred from the final examination.

Library Services. The library is open from 08:00 to 22:00 on weekdays. Students may borrow up to five books for fourteen days. The campus is closed during the winter semester break.`;

function textFile(content: string, name = 'policy.txt'): File {
  return new File([content], name, { type: 'text/plain' });
}

describe('browser-only local document Q&A', () => {
  it('parses a TXT file into page-scoped passages and answers with a verbatim quote', async () => {
    const document = await loadLocalDocument(textFile(POLICY_TEXT));
    expect(document.filename).toBe('policy.txt');
    expect(document.pageCount).toBe(1);
    expect(document.chunks.length).toBeGreaterThanOrEqual(1);
    expect(document.wordCount).toBeGreaterThan(30);

    const response = answerFromLocalDocument(
      document,
      'How many books can I borrow from the library?',
    );
    expect(response.provider).toBe('browser');
    expect(response.model).toBe('extractive preview');
    expect(response.retrieval_mode).toBe('keyword');
    expect(response.usage).toEqual({ prompt_tokens: 0, completion_tokens: 0 });
    expect(response.refused).toBe(false);
    expect(response.answerable).toBe(true);
    expect(response.sources).toHaveLength(1);

    const source = response.sources[0];
    expect(source.filename).toBe('policy.txt');
    expect(source.page).toBe(1);
    expect(source.quote).toContain('borrow up to five books');
    expect(source.passage).toContain(source.quote);
    expect(response.answer).toContain(source.quote);
    expect(response.answer).toContain('[1]');
    expect(source.score).toBeGreaterThan(0);
    expect(source.score).toBeLessThanOrEqual(1);
  });

  it('answers an attendance question with the policy sentence and refuses unrelated questions', async () => {
    const document = await loadLocalDocument(textFile(POLICY_TEXT));
    const attendance = answerFromLocalDocument(
      document,
      'What is the minimum attendance requirement for each course?',
    );
    expect(attendance.refused).toBe(false);
    expect(attendance.sources[0].quote).toContain('80% of scheduled classes');
    expect(attendance.sources[0].passage).toContain(attendance.sources[0].quote);

    // "campus" and "semester" exist in the file, but 2 of 5 query terms is below the coverage bar.
    const refusal = answerFromLocalDocument(
      document,
      'How much is a semester pass for the campus shuttle bus?',
    );
    expect(refusal.refused).toBe(true);
    expect(refusal.answerable).toBe(false);
    expect(refusal.answer).toBe(LOCAL_REFUSAL);
    expect(refusal.sources).toEqual([]);

    // A single matching generic term ("library") is not enough for a three-term question.
    const weak = answerFromLocalDocument(document, 'What is the library wifi password?');
    expect(weak.refused).toBe(true);
    expect(weak.answer).toBe(LOCAL_REFUSAL);
  });

  it('cites the matching page and keeps quotes verbatim across chunks', () => {
    const document: LocalDocument = {
      filename: 'multi_page_scholarships.pdf',
      sizeBytes: 2048,
      pageCount: 2,
      wordCount: 38,
      flaggedChunks: 0,
      chunks: [
        {
          id: 1,
          page: 1,
          content:
            'Admissions. Applicants must submit a completed form by 31 March. Late applications are not considered.',
        },
        {
          id: 2,
          page: 2,
          content:
            'Scholarships. The merit scholarship covers full tuition for four years. The bursary covers housing costs for eligible students.',
        },
      ],
    };

    const scholarship = answerFromLocalDocument(
      document,
      'How much tuition does the merit scholarship cover?',
    );
    expect(scholarship.refused).toBe(false);
    expect(scholarship.sources[0].page).toBe(2);
    expect(scholarship.sources[0].quote).toContain('merit scholarship covers full tuition');
    expect(scholarship.sources[0].passage).toContain(scholarship.sources[0].quote);
    expect(scholarship.answer).toContain('[1]');

    const admissions = answerFromLocalDocument(
      document,
      'When must applicants submit a completed form?',
    );
    expect(admissions.refused).toBe(false);
    expect(admissions.sources[0].page).toBe(1);
    expect(admissions.sources[0].quote).toContain('31 March');
  });

  it('splits a long TXT file into multiple chunks', async () => {
    const filler = 'General campus information for new students. '.repeat(80);
    const document = await loadLocalDocument(textFile(`Library Services. The library is open from 08:00 to 22:00 on weekdays.\n\n${filler}`));
    expect(document.chunks.length).toBeGreaterThan(1);
    const response = answerFromLocalDocument(document, 'What are the library hours on weekdays?');
    expect(response.refused).toBe(false);
    expect(response.sources[0].quote).toContain('08:00 to 22:00');
  });

  it('rejects unsupported, empty, oversized, and non-UTF-8 files with clear messages', async () => {
    await expect(loadLocalDocument(textFile('hello', 'notes.docx'))).rejects.toMatchObject({
      name: 'LocalFileError',
      message: 'Only .pdf and .txt files are supported.',
    });
    await expect(loadLocalDocument(textFile('', 'empty.txt'))).rejects.toBeInstanceOf(LocalFileError);
    await expect(loadLocalDocument(textFile('   \n\n  ', 'blank.txt'))).rejects.toMatchObject({
      message: /No selectable text/,
    });
    const badEncoding = new File([new Uint8Array([0xff, 0xfe, 0xfd])], 'bad.txt', {
      type: 'text/plain',
    });
    await expect(loadLocalDocument(badEncoding)).rejects.toMatchObject({
      message: 'The text file must be UTF-8 encoded.',
    });
    const oversized = textFile('hello', 'big.txt');
    Object.defineProperty(oversized, 'size', { value: MAX_LOCAL_FILE_BYTES + 1 });
    await expect(loadLocalDocument(oversized)).rejects.toMatchObject({
      message: 'File is too large. The maximum size is 10 MB.',
    });
  });
});
