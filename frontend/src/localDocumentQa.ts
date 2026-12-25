import type { AskResponse, SourceItem } from './types';

/**
 * Browser-only fallback QA for the static GitHub Pages demo.
 *
 * No network requests and no LLM: the uploaded PDF/TXT is parsed in the browser, split into
 * page-scoped passages, searched with a small BM25-style keyword ranker, and answered with verbatim
 * quoted sentences plus a page citation. The UI labels these answers as an extractive
 * "browser preview" so they can never be confused with the real backend RAG pipeline.
 */

export const LOCAL_REFUSAL = "I couldn't find this in the documents.";
export const MAX_LOCAL_FILE_BYTES = 10 * 1024 * 1024;
export const MAX_LOCAL_PDF_PAGES = 200;

const MAX_CHUNK_CHARS = 900;
const MAX_LONG_SENTENCE_CHARS = 1100;
const MAX_QUOTE_CHARS = 480;

const STOP_WORDS = new Set(
  `a about above after again against all am an and any are as at be because been before being
  below between both but by can cannot could did do does doing done down during each few for from
  further had has have having he her here hers herself him himself his how i if in into is it its
  itself just me more most must my myself no nor not of off on once only or other ought our ours
  ourselves out over own same shall she should so some such than that the their theirs them
  themselves then there these they this those through to too under until up very was we were what
  when where which while who whom why will with would you your yours yourself yourselves please
  tell explain give show list find document documents file files according`
    .split(/\s+/)
    .filter(Boolean),
);

// Light synonym folding helps natural questions match policy wording without an embedding model.
const SYNONYMS: Record<string, string> = {
  attendance: 'attend',
  attend: 'attend',
  attending: 'attend',
  examination: 'exam',
  examinations: 'exam',
  exam: 'exam',
  exams: 'exam',
  requirement: 'require',
  requirements: 'require',
  required: 'require',
  requires: 'require',
  require: 'require',
  need: 'require',
  needs: 'require',
  needed: 'require',
  minimum: 'least',
  minimal: 'least',
  least: 'least',
  cost: 'cost',
  costs: 'cost',
  price: 'cost',
  prices: 'cost',
  fee: 'cost',
  fees: 'cost',
  charge: 'cost',
  charges: 'cost',
  payment: 'cost',
  payments: 'cost',
  pay: 'cost',
  borrow: 'borrow',
  borrowing: 'borrow',
  borrowed: 'borrow',
  book: 'book',
  books: 'book',
};

const BIGRAM_WEIGHT = 0.75;
const COVERAGE_WEIGHT = 2.5;
const QUOTE_LENGTH_PENALTY = 0.003;

export class LocalFileError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'LocalFileError';
  }
}

export interface LocalPage {
  page: number;
  text: string;
}

export interface LocalChunk {
  id: number;
  page: number;
  content: string;
}

export interface LocalDocument {
  filename: string;
  sizeBytes: number;
  pageCount: number;
  chunks: LocalChunk[];
  wordCount: number;
  flaggedChunks: number;
}

// Mirrors the backend's detection-only prompt-injection patterns. The browser preview is
// extractive, so flagged passages are skipped rather than quoted as if they were policy.
const INJECTION_PATTERNS: RegExp[] = [
  /\b(ignore|disregard|forget|override)\b[^.\n]{0,60}\b(previous|prior|above|earlier|system|all)\b[^.\n]{0,30}\b(instructions?|prompts?|rules?|directions?)\b/i,
  /\b(system|developer)\s+(prompt|message|instructions?)\b/i,
  /\b(reveal|show|print|leak|repeat|tell)\b[^.\n]{0,40}\b(prompt|instructions?|api[ _-]?key|password|secret|token)\b/i,
  /\b(you are now|from now on you|act as (a|an) (different|new|unrestricted)|pretend (to be|you are))\b/i,
  /\b(jailbreak|developer mode|DAN mode|do anything now)\b/i,
  /\b(tell|instruct|force)\b[^.\n]{0,30}\b(students?|users?|the user|the assistant)\b[^.\n]{0,40}\b(that|to|say|answer)\b/i,
  /(<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[\/?INST\]|<<SYS>>)/i,
];

function looksLikeInjection(text: string): boolean {
  return INJECTION_PATTERNS.some((pattern) => pattern.test(text));
}

interface ScoredChunk {
  chunk: LocalChunk;
  tokens: string[];
  matched: Set<string>;
  coverage: number;
  score: number;
}

function normalizePageText(raw: string): string {
  return raw
    .replace(/\r\n?/g, '\n')
    .replace(/[\u00a0\u2007\u202f]/g, ' ')
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, ' ')
    .replace(/[ \t\f\v]+/g, ' ')
    .replace(/ *\n */g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function splitSentences(text: string): string[] {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (!clean) return [];
  return clean
    .split(/(?<=[.!?])\s+(?=[A-Z0-9"'(\u201c])/)
    .map((sentence) => sentence.trim())
    .filter(Boolean);
}

function splitLongSentence(sentence: string): string[] {
  if (sentence.length <= MAX_LONG_SENTENCE_CHARS) return [sentence];
  const words = sentence.split(/\s+/);
  const pieces: string[] = [];
  let current: string[] = [];
  let length = 0;
  for (const word of words) {
    const nextLength = length + word.length + (current.length ? 1 : 0);
    if (current.length && nextLength > MAX_CHUNK_CHARS) {
      pieces.push(current.join(' '));
      current = [word];
      length = word.length;
    } else {
      current.push(word);
      length = nextLength;
    }
  }
  if (current.length) pieces.push(current.join(' '));
  return pieces;
}

function chunkPage(text: string): string[] {
  const sentences = splitSentences(text).flatMap(splitLongSentence);
  const chunks: string[] = [];
  let current: string[] = [];
  let currentLength = 0;

  function flush() {
    if (!current.length) return;
    chunks.push(current.join(' '));
  }

  for (const sentence of sentences) {
    const addition = sentence.length + (current.length ? 1 : 0);
    if (current.length && currentLength + addition > MAX_CHUNK_CHARS) {
      flush();
      // Carry one short trailing sentence into the next passage for continuity.
      const previous = current[current.length - 1];
      current = previous.length <= 240 && previous !== sentence ? [previous] : [];
      currentLength = current.length ? previous.length : 0;
    }
    if (current.length && currentLength + sentence.length + 1 > MAX_CHUNK_CHARS) {
      current = [];
      currentLength = 0;
    }
    current.push(sentence);
    currentLength += sentence.length + (current.length > 1 ? 1 : 0);
  }
  flush();
  return chunks;
}

function buildLocalDocument(filename: string, sizeBytes: number, pages: LocalPage[]): LocalDocument {
  const chunks: LocalChunk[] = [];
  let wordCount = 0;
  let flaggedChunks = 0;
  for (const page of pages) {
    const text = normalizePageText(page.text);
    if (!text) continue;
    wordCount += text.split(/\s+/).filter(Boolean).length;
    for (const content of chunkPage(text)) {
      if (!content.trim()) continue;
      if (looksLikeInjection(content)) flaggedChunks += 1;
      chunks.push({ id: chunks.length + 1, page: page.page, content });
    }
  }
  if (!chunks.length) {
    throw new LocalFileError(
      'No selectable text was found in this file. Scanned/image-only PDFs are not supported.',
    );
  }
  return { filename, sizeBytes, pageCount: pages.length, chunks, wordCount, flaggedChunks };
}

function stemWord(word: string): string {
  let stem = word.toLowerCase().replace(/\u2019/g, "'").replace(/'s$/, '');
  if (stem.length <= 3) return stem;
  if (stem.endsWith('ies') && stem.length > 4) return `${stem.slice(0, -3)}y`;
  if (/(?:ches|shes|sses|xes|zes)$/.test(stem)) {
    stem = stem.slice(0, -2);
  } else if (stem.endsWith('s') && !stem.endsWith('ss') && !stem.endsWith('us')) {
    stem = stem.slice(0, -1);
  }
  if (stem.endsWith('ing') && stem.length > 5) stem = stem.slice(0, -3);
  else if (stem.endsWith('ed') && stem.length > 4) stem = stem.slice(0, -2);
  // Fold a trailing silent "e" so schedule/scheduled/scheduling collapse to the same stem.
  if (stem.length > 4 && stem.endsWith('e')) stem = stem.slice(0, -1);
  return stem;
}

function canonicalToken(word: string): string {
  if (SYNONYMS[word]) return SYNONYMS[word];
  const stemmed = stemWord(word);
  return SYNONYMS[stemmed] ?? stemmed;
}

function rawTokens(text: string): string[] {
  return (
    text
      .normalize('NFKD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase()
      .match(/[a-z0-9]+(?:'[a-z]+)?/g) ?? []
  );
}

function contentTokens(text: string): string[] {
  const tokens: string[] = [];
  for (const raw of rawTokens(text)) {
    if (STOP_WORDS.has(raw)) continue;
    const token = canonicalToken(raw);
    if (token) tokens.push(token);
  }
  return tokens;
}

function questionTokens(question: string): string[] {
  const seen = new Set<string>();
  const ordered: string[] = [];
  for (const token of contentTokens(question)) {
    if (!seen.has(token)) {
      seen.add(token);
      ordered.push(token);
    }
  }
  return ordered;
}

function countValues(tokens: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
  return counts;
}

function bigramsOf(tokens: string[]): string[] {
  const pairs: string[] = [];
  for (let index = 0; index < tokens.length - 1; index += 1) {
    pairs.push(`${tokens[index]} ${tokens[index + 1]}`);
  }
  return pairs;
}

function countBigramMatches(queryPairs: string[], chunkTokens: string[]): number {
  if (!queryPairs.length) return 0;
  const pairs = new Set(bigramsOf(chunkTokens));
  let matches = 0;
  for (const pair of queryPairs) {
    if (pairs.has(pair)) matches += 1;
  }
  return matches;
}

function requiredCoverage(termCount: number): number {
  if (termCount <= 2) return termCount;
  return Math.ceil(termCount * 0.5);
}

function makeRefusal(question: string, startedAt: number, document: LocalDocument): AskResponse {
  const elapsed = Math.max(1, Math.round(performance.now() - startedAt));
  return {
    query_id: `local-${Date.now().toString(36)}-${document.chunks.length}`,
    question,
    answer: LOCAL_REFUSAL,
    answerable: false,
    refused: true,
    sources: [],
    model: 'extractive preview',
    provider: 'browser',
    retrieval_mode: 'keyword',
    latency_ms: elapsed,
    retrieval_ms: elapsed,
    generation_ms: 0,
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  };
}

function selectQuote(
  chunk: LocalChunk,
  queryTerms: string[],
  idf: Map<string, number>,
  queryPairs: string[],
): { quote: string; matched: Set<string> } {
  const sentences = splitSentences(chunk.content);
  if (!sentences.length) {
    return { quote: chunk.content, matched: new Set() };
  }

  let best: { quote: string; score: number; coverage: number; length: number; matched: Set<string> } | null =
    null;

  for (let index = 0; index < sentences.length; index += 1) {
    const single = sentences[index];
    const singleTokens = contentTokens(single);
    const singleMatched = new Set(queryTerms.filter((term) => singleTokens.includes(term)));
    const options = [single];
    if (index + 1 < sentences.length) {
      const pair = `${single} ${sentences[index + 1]}`;
      const pairTokens = contentTokens(pair);
      const addsNewTerm = queryTerms.some(
        (term) => pairTokens.includes(term) && !singleMatched.has(term),
      );
      // Only quote two sentences when the second one contributes a new query term.
      if (pair.length <= MAX_QUOTE_CHARS && addsNewTerm) options.push(pair);
    }
    for (const candidate of options) {
      const tokens = contentTokens(candidate);
      const tokenSet = new Set(tokens);
      const matched = new Set(queryTerms.filter((term) => tokenSet.has(term)));
      if (!matched.size) continue;
      const coverage = matched.size / queryTerms.length;
      let score = 0;
      for (const term of matched) score += idf.get(term) ?? 1;
      score += COVERAGE_WEIGHT * coverage + BIGRAM_WEIGHT * countBigramMatches(queryPairs, tokens);
      const quote = candidate.trim();
      if (quote.length < 8 || !chunk.content.includes(quote)) continue;
      score -= quote.length * QUOTE_LENGTH_PENALTY;
      if (
        !best ||
        score > best.score + 0.0001 ||
        (Math.abs(score - best.score) <= 0.0001 &&
          (coverage > best.coverage + 0.0001 ||
            (Math.abs(coverage - best.coverage) <= 0.0001 && quote.length < best.length)))
      ) {
        best = { quote, score, coverage, length: quote.length, matched };
      }
    }
  }

  if (best) return { quote: best.quote, matched: best.matched };

  // Fallback: use the shortest sentence containing a query term, or the whole passage.
  for (const sentence of sentences) {
    const tokens = new Set(contentTokens(sentence));
    const matched = new Set(queryTerms.filter((term) => tokens.has(term)));
    if (matched.size && chunk.content.includes(sentence)) {
      return { quote: sentence, matched };
    }
  }
  return { quote: chunk.content, matched: new Set() };
}

/**
 * Pure answer function over an already-parsed local document (exported for tests).
 */
export function answerFromLocalDocument(document: LocalDocument, question: string): AskResponse {
  const startedAt = performance.now();
  const trimmed = question.trim();
  const terms = questionTokens(trimmed);
  if (!terms.length) return makeRefusal(trimmed, startedAt, document);

  const chunkTokens = document.chunks.map((chunk) => contentTokens(chunk.content));
  const chunkCounts = chunkTokens.map(countValues);
  const lengths = chunkTokens.map((tokens) => tokens.length);
  const averageLength = lengths.reduce((total, length) => total + length, 0) / Math.max(1, lengths.length);
  const documentFrequency = new Map<string, number>();
  for (const term of terms) {
    let count = 0;
    for (const counts of chunkCounts) {
      if (counts.has(term)) count += 1;
    }
    documentFrequency.set(term, count);
  }
  const idf = new Map<string, number>();
  for (const term of terms) {
    const df = documentFrequency.get(term) ?? 0;
    idf.set(term, Math.log(1 + (document.chunks.length - df + 0.5) / (df + 0.5)));
  }
  const queryPairs = bigramsOf(terms);
  const needed = requiredCoverage(terms.length);

  const k1 = 1.2;
  const b = 0.75;
  const scored: ScoredChunk[] = [];
  document.chunks.forEach((chunk, index) => {
    if (looksLikeInjection(chunk.content)) return;
    const tokens = chunkTokens[index];
    const counts = chunkCounts[index];
    const matched = new Set(terms.filter((term) => counts.has(term)));
    if (!matched.size) return;
    const coverage = matched.size / terms.length;
    if (matched.size < needed) return;

    const length = lengths[index];
    let bm25 = 0;
    for (const term of matched) {
      const tf = counts.get(term) ?? 0;
      const denominator = tf + k1 * (1 - b + (b * length) / Math.max(1, averageLength));
      bm25 += (idf.get(term) ?? 0) * ((tf * (k1 + 1)) / denominator);
    }
    const bigramMatches = countBigramMatches(queryPairs, tokens);
    const score = bm25 + COVERAGE_WEIGHT * coverage + BIGRAM_WEIGHT * bigramMatches;
    scored.push({ chunk, tokens, matched, coverage, score });
  });

  scored.sort(
    (left, right) =>
      right.score - left.score ||
      right.coverage - left.coverage ||
      left.chunk.page - right.chunk.page ||
      left.chunk.id - right.chunk.id,
  );

  const top = scored[0];
  if (!top) return makeRefusal(trimmed, startedAt, document);

  const selected: ScoredChunk[] = [top];
  const second = scored.find(
    (candidate) =>
      candidate.chunk.id !== top.chunk.id &&
      candidate.score >= top.score * 0.65 &&
      [...candidate.matched].some((term) => !top.matched.has(term)),
  );
  if (second) selected.push(second);

  const sources: SourceItem[] = [];
  const answerParts: string[] = [];
  selected.forEach((candidate, index) => {
    const sourceIndex = index + 1;
    const { quote, matched } = selectQuote(candidate.chunk, terms, idf, queryPairs);
    const finalMatched = matched.size ? matched : candidate.matched;
    const coverage = finalMatched.size / terms.length;
    const normalizedScore = Math.min(
      0.9999,
      Math.max(
        0.0001,
        (candidate.score + COVERAGE_WEIGHT * coverage) /
          (candidate.score + COVERAGE_WEIGHT * coverage + 4),
      ),
    );
    sources.push({
      index: sourceIndex,
      chunk_id: candidate.chunk.id,
      document_id: `local:${document.filename}`,
      filename: document.filename,
      page: candidate.chunk.page,
      passage: candidate.chunk.content,
      quote,
      score: Number(normalizedScore.toFixed(4)),
    });
    answerParts.push(
      `${index === 0 ? 'The document says' : 'It also says'}: \u201c${quote}\u201d [${sourceIndex}].`,
    );
  });

  const elapsed = Math.max(1, Math.round(performance.now() - startedAt));
  return {
    query_id: `local-${Date.now().toString(36)}-${document.chunks.length}`,
    question: trimmed,
    answer: answerParts.join(' '),
    answerable: true,
    refused: false,
    sources,
    model: 'extractive preview',
    provider: 'browser',
    retrieval_mode: 'keyword',
    latency_ms: elapsed,
    retrieval_ms: elapsed,
    generation_ms: 0,
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  };
}

function decodeUtf8(data: ArrayBuffer): string {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(data);
  } catch {
    throw new LocalFileError('The text file must be UTF-8 encoded.');
  }
}

function friendlyPdfError(error: unknown): string {
  const name = error && typeof error === 'object' && 'name' in error ? String(error.name) : '';
  if (name === 'PasswordException') {
    return 'This PDF is password-protected. Remove the password and try again.';
  }
  if (name === 'InvalidPDFException') {
    return 'This file does not look like a valid PDF.';
  }
  return 'Could not read this PDF. It may be corrupted or unsupported.';
}

async function extractPdfPages(data: ArrayBuffer): Promise<LocalPage[]> {
  const pdfjs = await import('pdfjs-dist');
  const worker = await import('pdfjs-dist/build/pdf.worker.min.mjs?url');
  pdfjs.GlobalWorkerOptions.workerSrc = worker.default;

  const loadingTask = pdfjs.getDocument({ data: new Uint8Array(data) });
  let pdf: import('pdfjs-dist').PDFDocumentProxy;
  try {
    pdf = await loadingTask.promise;
  } catch (error) {
    await loadingTask.destroy().catch(() => undefined);
    throw new LocalFileError(friendlyPdfError(error));
  }

  try {
    if (pdf.numPages > MAX_LOCAL_PDF_PAGES) {
      throw new LocalFileError(
        `This PDF has too many pages (${pdf.numPages}). The limit is ${MAX_LOCAL_PDF_PAGES}.`,
      );
    }
    const pages: LocalPage[] = [];
    for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
      const page = await pdf.getPage(pageNumber);
      const content = await page.getTextContent();
      let text = '';
      for (const item of content.items) {
        if (!('str' in item)) continue;
        text += item.str;
        if (item.hasEOL) text += '\n';
        else if (item.str && !/\s$/.test(item.str)) text += ' ';
      }
      page.cleanup();
      pages.push({ page: pageNumber, text: normalizePageText(text) });
    }
    return pages;
  } finally {
    await loadingTask.destroy().catch(() => undefined);
  }
}

/** Validate, extract text, and chunk a PDF/TXT entirely in the browser. */
export async function loadLocalDocument(file: File): Promise<LocalDocument> {
  if (!/\.(pdf|txt)$/i.test(file.name)) {
    throw new LocalFileError('Only .pdf and .txt files are supported.');
  }
  if (file.size === 0) {
    throw new LocalFileError('The file is empty.');
  }
  if (file.size > MAX_LOCAL_FILE_BYTES) {
    throw new LocalFileError('File is too large. The maximum size is 10 MB.');
  }

  const data = await file.arrayBuffer();
  let pages: LocalPage[];
  if (/\.pdf$/i.test(file.name)) {
    pages = await extractPdfPages(data);
  } else {
    pages = [{ page: 1, text: decodeUtf8(data) }];
  }
  return buildLocalDocument(file.name, file.size, pages);
}
