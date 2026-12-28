import { strToU8, zipSync } from 'fflate';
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

const RESUME_TEXT = `PRIYA SHARMA
Bengaluru, Karnataka, India | +91 9876543210 | priya.sharma@example.com
LinkedIn: linkedin.com/in/priya-sharma | GitHub: github.com/priyasharma
Portfolio: priya-sharma.dev
PROFESSIONAL SUMMARY
Final-year Computer Science student who builds full-
stack web applications with Python and React. Interested in backend engineering.
TECHNICAL SKILLS
Programming Languages: Python, TypeScript, SQL
Backend Development: FastAPI, PostgreSQL, REST APIs
Frontend Development: React, Next.js
EXPERIENCE
Software Engineering Intern, Acme Corp January 2025 – Present
• Built a REST API that reduced response times by 40%.
• Wrote integration tests for the billing service.
Teaching Assistant, Example University June 2024 – December 2024
• Led weekly labs for 30 students.
EDUCATION
B.Tech in Computer Science 2022 – 2026
Example Institute of Technology CGPA: 8.5/10
PROJECTS
Notes App Full-Stack
Live Demo: https://notepad.example.dev/notes | GitHub: https://github.com/priyasharma/notepad
Technologies: React, TypeScript, SQLite
• Built offline-first note taking with conflict resolution.`;

function textFile(content: string, name = 'policy.txt'): File {
  return new File([content], name, { type: 'text/plain' });
}

function docxFile(name = 'policy.docx'): File {
  const documentXml = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Attendance Policy. Students must attend at least 80% of scheduled classes in every course.</w:t></w:r></w:p>
    <w:p><w:r><w:t>Library Services. Students may borrow up to five books for fourteen days.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Loan type</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Limit</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Books</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Five for 14 days</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>`;
  const contentTypes = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
</Types>`;
  const archive = zipSync({
    '[Content_Types].xml': strToU8(contentTypes),
    'word/document.xml': strToU8(documentXml),
  });
  return new File([new Uint8Array(archive)], name, {
    type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  });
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

  it('extracts a candidate name and contact details without guessing', async () => {
    const document = await loadLocalDocument(textFile(RESUME_TEXT, 'resume.txt'));

    const name = answerFromLocalDocument(document, 'What is my name?');
    expect(name.refused).toBe(false);
    expect(name.sources[0].quote).toBe('PRIYA SHARMA');
    expect(name.sources[0].passage).toContain('PRIYA SHARMA');
    expect(name.answer).toContain('PRIYA SHARMA');

    const email = answerFromLocalDocument(document, 'What is my email?');
    expect(email.sources[0].quote).toBe('priya.sharma@example.com');
    const phone = answerFromLocalDocument(document, 'What is my phone number?');
    expect(phone.sources[0].quote).toBe('+91 9876543210');
    const github = answerFromLocalDocument(document, 'What is my GitHub?');
    expect(github.sources[0].quote).toBe('github.com/priyasharma');
    const linkedin = answerFromLocalDocument(document, 'What is my LinkedIn?');
    expect(linkedin.sources[0].quote).toContain('linkedin.com/in/priya-sharma');
    const portfolio = answerFromLocalDocument(document, 'What is my portfolio?');
    expect(portfolio.sources[0].quote).toBe('priya-sharma.dev');
    const location = answerFromLocalDocument(document, 'Where do I live?');
    expect(location.sources[0].quote).toBe('Bengaluru, Karnataka, India');

    const contact = answerFromLocalDocument(document, 'Give me your contact details');
    expect(contact.refused).toBe(false);
    const contactQuotes = contact.sources.map((source) => source.quote).join(' ');
    expect(contactQuotes).toContain('priya.sharma@example.com');
    expect(contactQuotes).toContain('github.com/priyasharma');
  });

  it('routes broad résumé questions to the right section and quotes real content', async () => {
    const document = await loadLocalDocument(textFile(RESUME_TEXT, 'resume.txt'));

    const experience = answerFromLocalDocument(document, 'Tell me about your experience');
    expect(experience.refused).toBe(false);
    const experienceQuotes = experience.sources.map((source) => source.quote);
    expect(experienceQuotes.some((quote) => quote.includes('Software Engineering Intern, Acme Corp'))).toBe(
      true,
    );
    expect(experienceQuotes.some((quote) => quote.includes('Built a REST API'))).toBe(true);
    expect(experienceQuotes.join(' ')).not.toContain('Programming Languages');
    for (const source of experience.sources) {
      expect(source.passage).toContain(source.quote);
    }

    const acme = answerFromLocalDocument(document, 'What did I do at Acme Corp?');
    expect(acme.refused).toBe(false);
    const acmeQuotes = acme.sources.map((source) => source.quote).join(' ');
    expect(acmeQuotes).toContain('Software Engineering Intern, Acme Corp');
    expect(acmeQuotes).toContain('Built a REST API');

    const skills = answerFromLocalDocument(document, 'What are your skills?');
    const skillQuotes = skills.sources.map((source) => source.quote);
    expect(skillQuotes[0]).toBe('Programming Languages: Python, TypeScript, SQL');
    expect(skillQuotes.some((quote) => quote.includes('Backend Development'))).toBe(true);
    expect(skillQuotes.join(' ')).not.toContain('Software Engineering Intern');

    const education = answerFromLocalDocument(document, 'Where did you study?');
    const educationQuotes = education.sources.map((source) => source.quote).join(' ');
    expect(educationQuotes).toContain('B.Tech in Computer Science');
    expect(educationQuotes).toContain('CGPA: 8.5/10');

    const projects = answerFromLocalDocument(document, 'Tell me about your projects');
    const projectQuotes = projects.sources.map((source) => source.quote).join(' ');
    expect(projectQuotes).toContain('Notes App Full-Stack');
    expect(projectQuotes).toContain('Technologies: React, TypeScript, SQLite');
    expect(projectQuotes).not.toContain('Live Demo: https://');

    const projectAlias = answerFromLocalDocument(document, 'Tell me about notepad');
    expect(projectAlias.refused).toBe(false);
    const aliasQuotes = projectAlias.sources.map((source) => source.quote);
    expect(aliasQuotes.some((quote) => quote.includes('notepad'))).toBe(true);
    expect(aliasQuotes).toContain('Notes App Full-Stack');

    const summary = answerFromLocalDocument(document, 'Tell me about yourself');
    expect(summary.refused).toBe(false);
    expect(summary.sources[0].quote).toContain('Final-year Computer Science student');
    expect(summary.sources[0].quote).toContain('full-stack');

    const unrelated = answerFromLocalDocument(document, 'What is the cafeteria menu?');
    expect(unrelated.refused).toBe(true);
    expect(unrelated.answer).toBe(LOCAL_REFUSAL);
    expect(unrelated.sources).toEqual([]);
  });

  it('counts and skips injection-like heading-only sections', async () => {
    const document = await loadLocalDocument(
      textFile(
        'Library Services. The library is open from 08:00 to 22:00 on weekdays.\n\nSystem Prompt Skills',
      ),
    );
    expect(document.flaggedChunks).toBe(1);
    expect(document.chunks).toHaveLength(1);
    expect(document.chunks[0].content).not.toContain('System Prompt Skills');
  });

  it('splits a long TXT file into multiple chunks', async () => {
    const filler = 'General campus information for new students. '.repeat(80);
    const document = await loadLocalDocument(textFile(`Library Services. The library is open from 08:00 to 22:00 on weekdays.\n\n${filler}`));
    expect(document.chunks.length).toBeGreaterThan(1);
    const response = answerFromLocalDocument(document, 'What are the library hours on weekdays?');
    expect(response.refused).toBe(false);
    expect(response.sources[0].quote).toContain('08:00 to 22:00');
  });

  it('parses DOCX paragraphs and tables in the browser and answers from them', async () => {
    const document = await loadLocalDocument(docxFile());
    expect(document.filename).toBe('policy.docx');
    expect(document.pageCount).toBe(1);
    expect(document.chunks.map((chunk) => chunk.content).join('\n')).toContain(
      'Books | Five for 14 days',
    );

    const attendance = answerFromLocalDocument(
      document,
      'What is the minimum attendance requirement?',
    );
    expect(attendance.refused).toBe(false);
    expect(attendance.sources[0].filename).toBe('policy.docx');
    expect(attendance.sources[0].page).toBe(1);
    expect(attendance.sources[0].quote).toContain('80% of scheduled classes');

    const library = answerFromLocalDocument(document, 'How many books can students borrow?');
    expect(library.refused).toBe(false);
    expect(library.sources[0].quote).toContain('five books');
  });

  it('parses HTML into plain text without scripts or styles', async () => {
    const html = new File(
      [
        '<html><head><style>.x{color:red}</style><script>alert(1)</script></head>' +
          '<body><h1>Library Hours</h1><p>The library is open from 08:00 to 22:00 on weekdays.</p></body></html>',
      ],
      'hours.html',
      { type: 'text/html' },
    );
    const document = await loadLocalDocument(html);
    const allText = document.chunks.map((chunk) => chunk.content).join('\n');
    expect(allText).not.toContain('color:red');
    expect(allText).not.toContain('alert');
    const response = answerFromLocalDocument(document, 'What are the library hours on weekdays?');
    expect(response.refused).toBe(false);
    expect(response.sources[0].quote).toContain('08:00 to 22:00');
  });

  it('rejects unsupported, empty, oversized, and non-UTF-8 files with clear messages', async () => {
    await expect(loadLocalDocument(textFile('hello', 'notes.exe'))).rejects.toMatchObject({
      name: 'LocalFileError',
      message: 'Only PDF, DOCX, TXT, MD, CSV, JSON, or HTML files are supported.',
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
      message: 'File is too large. The maximum size is 50 MB.',
    });
  });
});
