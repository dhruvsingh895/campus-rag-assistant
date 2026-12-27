import type { AskResponse, SourceItem } from './types';
import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  SUPPORTED_TYPES_LABEL,
  isSupportedUploadName,
} from './uploadSupport';

/**
 * Browser-only fallback QA for the static GitHub Pages demo.
 *
 * No network requests and no LLM: the uploaded PDF, DOCX, or UTF-8 text file is parsed in the
 * browser into line-aware, section-scoped passages, searched with a small BM25-style keyword
 * ranker, and answered with verbatim quoted sentences plus a page citation. A few transparent
 * extractive shortcuts (resume-style name/contact lookups and section routing) improve common
 * questions without inventing words. The UI labels these answers as an extractive "browser
 * preview" so they can never be confused with the real backend RAG pipeline.
 */

export const LOCAL_REFUSAL = "I couldn't find this in the documents.";
export const MAX_LOCAL_FILE_BYTES = MAX_UPLOAD_BYTES;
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
  tell explain give show list find document documents file files according also much many know
  knows current currently recent recently latest now go going went use uses used using say says
  said state states stated mention mentions s t d m re ve ll`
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
  intern: 'intern',
  interns: 'intern',
  internship: 'intern',
  internships: 'intern',
  interned: 'intern',
  interning: 'intern',
  built: 'build',
  builds: 'build',
  graduated: 'study',
  graduates: 'study',
  graduation: 'study',
};

const BIGRAM_WEIGHT = 0.75;
const COVERAGE_WEIGHT = 2.5;
const QUOTE_LENGTH_PENALTY = 0.003;
const SECTION_INTENT_BOOST = 1.75;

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

export type LocalSectionKind =
  | 'summary'
  | 'skills'
  | 'experience'
  | 'education'
  | 'projects'
  | 'certifications';

export interface LocalChunk {
  id: number;
  page: number;
  content: string;
  section?: string;
  sectionKind?: LocalSectionKind;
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
  matched: Set<string>;
  coverage: number;
  score: number;
}

interface AnswerExtract {
  chunk: LocalChunk;
  quote: string;
  score: number;
}

function normalizePageText(raw: string): string {
  return raw
    .replace(/\r\n?/g, '\n')
    .replace(/[\u00a0\u2007\u202f]/g, ' ')
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, ' ')
    .replace(/\u00ad/g, '')
    .replace(/[ \t\f\v]+/g, ' ')
    .replace(/ *\n */g, '\n')
    // Re-join words split across PDF lines (e.g. "full-\nstack" -> "full-stack").
    .replace(/([A-Za-z])-\n([a-z])/g, '$1-$2')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function splitSentences(text: string): string[] {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (!clean) return [];
  const raw = clean.split(/(?<=[.!?])\s+(?=[A-Z0-9"'(\u201c])/);
  const merged: string[] = [];
  for (const part of raw) {
    const previous = merged[merged.length - 1];
    if (
      previous &&
      (/\b(?:mr|mrs|ms|dr|prof|pt|sr|jr|st|vs|etc|no|fig|dept|univ|inc|ltd|co|e\.g|i\.e)\.$/i.test(
        previous,
      ) ||
        /(?:^|\s)(?:[A-Za-z]\.){1,4}$/.test(previous))
    ) {
      merged[merged.length - 1] = `${previous} ${part}`;
    } else {
      merged.push(part);
    }
  }
  return merged.map((sentence) => sentence.trim()).filter(Boolean);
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

// Section headings are detected by a small known vocabulary plus heading shape. Keeping the
// heading out of quote candidates means broad questions ("tell me about your experience")
// answer with real content instead of just the section title.
const SECTION_PATTERNS: Array<[LocalSectionKind, RegExp]> = [
  ['summary', /\b(?:professional\s+)?summary\b|\bprofile\b|\bobjective\b/i],
  ['skills', /\b(?:technical\s+)?skills?\b|\btechnical\s+competenc(?:y|ies)\b|\btechnologies\b/i],
  ['experience', /\b(?:work\s+|professional\s+|employment\s+)?experience\b|\bemployment\b|\bwork\s+history\b/i],
  ['education', /\beducation\b|\bacademic\b|\bqualifications?\b/i],
  ['projects', /\bprojects?\b/i],
  ['certifications', /\bcertifications?\b|\bcertificates?\b|\bachievements?\b|\bawards?\b|\bhonou?rs?\b/i],
];

function isBulletLine(line: string): boolean {
  return /^(?:[•●▪◦‣·*\-])\s+\S/.test(line.trim());
}

function isLabelLine(line: string): boolean {
  // Require whitespace after the colon so clock times such as "08:00" are not treated as labels.
  return /^[A-Z][A-Za-z0-9 &/+().#'’-]{1,52}:\s+\S/.test(line.trim());
}

function isContactishLine(line: string): boolean {
  return /[@|]|https?:\/\/|www\.|linkedin\.com|github\.com/i.test(line);
}

function hasDateRangeOrCgpa(line: string): boolean {
  return (
    /\b(?:19|20)\d{2}\s*[–—-]\s*(?:[A-Z][a-z]+\s+)?(?:(?:19|20)\d{2}|present|current|now)\b/i.test(
      line,
    ) || /\b(?:CGPA|GPA)\b/i.test(line)
  );
}

function headingKindOf(line: string): LocalSectionKind | null {
  const trimmed = line.trim();
  if (!trimmed || trimmed.length > 64) return null;
  if (/[.!?;]$/.test(trimmed)) return null;
  if (isBulletLine(trimmed)) return null;
  if (isLabelLine(trimmed)) return null;
  if (/[@|]|https?:\/\//i.test(trimmed)) return null;
  const normalized = trimmed.replace(/[:：]\s*$/, '').trim();
  if (/[()[\],;:]/.test(normalized)) return null;
  const words = normalized.split(/\s+/);
  if (!words.length || words.length > 6) return null;
  const letters = normalized.replace(/[^A-Za-z]/g, '');
  if (letters.length < 3) return null;
  const upper = normalized.replace(/[^A-Z]/g, '');
  const allCaps = upper.length / letters.length >= 0.78;
  const connectors = new Set(['and', 'or', 'of', 'for', 'the', 'in', 'to', '&']);
  const titleCase = words.every(
    (word) => connectors.has(word.toLowerCase()) || /^[A-Z0-9]/.test(word),
  );
  if (!allCaps && !titleCase) return null;
  for (const [kind, pattern] of SECTION_PATTERNS) {
    if (pattern.test(normalized)) return kind;
  }
  return null;
}

interface RawSection {
  heading: string | null;
  kind: LocalSectionKind | null;
  units: string[];
}

interface OpenBlock {
  kind: 'prose' | 'single' | 'bullet';
  lines: string[];
}

function parsePageSections(text: string): RawSection[] {
  const lines = text.split('\n');
  const sections: RawSection[] = [];
  let current: RawSection = { heading: null, kind: null, units: [] };
  let block: OpenBlock | null = null;

  function flushBlock() {
    if (!block) return;
    const { kind, lines: blockLines } = block;
    block = null;
    const joined = blockLines.join(' ').replace(/\s+/g, ' ').trim();
    if (!joined) return;
    if (kind === 'prose') {
      for (const sentence of splitSentences(joined)) {
        for (const piece of splitLongSentence(sentence)) current.units.push(piece);
      }
    } else {
      current.units.push(joined);
    }
  }

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index].trim();
    if (!line) {
      flushBlock();
      continue;
    }
    const kind = headingKindOf(line);
    if (kind) {
      flushBlock();
      if (current.units.length || current.heading) sections.push(current);
      current = { heading: line, kind, units: [] };
      continue;
    }
    if (isBulletLine(line)) {
      flushBlock();
      block = { kind: 'bullet', lines: [line] };
      continue;
    }
    const next = (lines[index + 1] ?? '').trim();
    const nextStartsNew =
      next !== '' &&
      (isBulletLine(next) || isContactishLine(next) || headingKindOf(next) !== null);
    const previousBlockLine = block?.lines[block.lines.length - 1]?.trim() ?? '';
    const breaksBulletForTitle =
      block?.kind === 'bullet' &&
      /[.!?]$/.test(previousBlockLine) &&
      !/[.!?]$/.test(line) &&
      nextStartsNew;
    const standalone =
      isLabelLine(line) ||
      isContactishLine(line) ||
      hasDateRangeOrCgpa(line) ||
      breaksBulletForTitle;
    if (standalone) {
      flushBlock();
      block = { kind: 'single', lines: [line] };
      continue;
    }
    if (!block) {
      block = { kind: 'prose', lines: [line] };
    } else {
      block.lines.push(line);
    }
  }
  flushBlock();
  if (current.units.length || current.heading) sections.push(current);
  return sections;
}

function buildLocalDocument(filename: string, sizeBytes: number, pages: LocalPage[]): LocalDocument {
  const chunks: LocalChunk[] = [];
  let wordCount = 0;
  let flaggedChunks = 0;

  for (const page of pages) {
    const text = normalizePageText(page.text);
    if (!text) continue;
    wordCount += text.split(/\s+/).filter(Boolean).length;
    for (const section of parsePageSections(text)) {
      if (!section.units.length) {
        if (section.heading) {
          const content = looksLikeInjection(section.heading) ? '' : section.heading;
          if (content) {
            if (looksLikeInjection(content)) flaggedChunks += 1;
            chunks.push({
              id: chunks.length + 1,
              page: page.page,
              content,
              section: section.heading,
              sectionKind: section.kind ?? undefined,
            });
          }
        }
        continue;
      }
      const heading = section.heading;
      const budget = MAX_CHUNK_CHARS - (heading ? heading.length + 1 : 0);
      let group: string[] = [];
      let groupLength = 0;

      function emitGroup() {
        if (!group.length) return;
        const content = (heading ? [heading, ...group] : group).join('\n');
        if (!content.trim()) return;
        if (looksLikeInjection(content)) flaggedChunks += 1;
        chunks.push({
          id: chunks.length + 1,
          page: page.page,
          content,
          section: heading ?? undefined,
          sectionKind: section.kind ?? undefined,
        });
        group = [];
        groupLength = 0;
      }

      for (const unit of section.units) {
        const addition = unit.length + 1;
        if (group.length && groupLength + addition > budget) emitGroup();
        group.push(unit);
        groupLength += addition;
      }
      emitGroup();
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

function normalizedScore(raw: number): number {
  const value = Math.max(0.0001, raw);
  return Number(Math.min(0.9999, value / (value + 4)).toFixed(4));
}

function queryId(document: LocalDocument): string {
  return `local-${Date.now().toString(36)}-${document.chunks.length}`;
}

function makeRefusal(question: string, startedAt: number, document: LocalDocument): AskResponse {
  const elapsed = Math.max(1, Math.round(performance.now() - startedAt));
  return {
    query_id: queryId(document),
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

function buildAnswer(
  question: string,
  document: LocalDocument,
  extracts: AnswerExtract[],
  startedAt: number,
): AskResponse {
  const sources: SourceItem[] = extracts.map((extract, index) => ({
    index: index + 1,
    chunk_id: extract.chunk.id,
    document_id: `local:${document.filename}`,
    filename: document.filename,
    page: extract.chunk.page,
    passage: extract.chunk.content,
    quote: extract.quote,
    score: normalizedScore(extract.score),
  }));
  const answerParts = extracts.map(
    (extract, index) =>
      `${index === 0 ? 'The document says' : 'It also says'}: \u201c${extract.quote}\u201d [${index + 1}].`,
  );
  const elapsed = Math.max(1, Math.round(performance.now() - startedAt));
  return {
    query_id: queryId(document),
    question,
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

function tokenSet(words: string[]): Set<string> {
  return new Set(words.flatMap((word) => contentTokens(word)));
}

const INTENT_TOKENS: Record<LocalSectionKind, Set<string>> = {
  summary: tokenSet([
    'summary',
    'profile',
    'overview',
    'background',
    'introduction',
    'introduce',
    'yourself',
  ]),
  skills: tokenSet([
    'skill',
    'skills',
    'technology',
    'technologies',
    'tech',
    'stack',
    'tool',
    'tools',
    'programming',
    'language',
    'languages',
    'framework',
    'frameworks',
  ]),
  experience: tokenSet([
    'experience',
    'work',
    'worked',
    'working',
    'employment',
    'job',
    'jobs',
    'internship',
    'internships',
    'intern',
    'interns',
    'career',
    'role',
    'roles',
    'position',
    'positions',
    'company',
    'companies',
    'employer',
    'organization',
    'organisation',
    'firm',
    'professional',
  ]),
  education: tokenSet([
    'education',
    'educational',
    'study',
    'studies',
    'studied',
    'degree',
    'university',
    'college',
    'school',
    'academic',
    'qualification',
    'qualifications',
    'cgpa',
    'gpa',
    'grade',
    'grades',
    'marks',
    'graduated',
    'graduation',
  ]),
  projects: tokenSet(['project', 'projects', 'built', 'build', 'builds', 'building']),
  certifications: tokenSet([
    'certification',
    'certifications',
    'certificate',
    'certificates',
    'achievement',
    'achievements',
    'award',
    'awards',
    'honor',
    'honors',
    'honour',
    'honours',
  ]),
};

const SECTION_INTENT_PATTERNS: Array<[LocalSectionKind, RegExp]> = [
  [
    'education',
    /\b(?:education|educational|academic|qualifications?|degree|university|college|school|cgpa|gpa|grades?|marks?)\b|\b(?:where|what|which)\b[^?]{0,40}\b(?:study|studied|studies|graduated|graduate)\b|\bstud(?:y|ied|ies)\b|\bgraduat(?:e|ed|ion)\b/i,
  ],
  [
    'summary',
    /\b(?:summary|profile|overview|introduction|introduce|background)\b|\babout\s+(?:yourself|you|me|him|her|them|the\s+candidate|the\s+applicant)\b|\bwho\s+are\s+(?:you|they)\b|\b(?:candidate|applicant)\s+(?:profile|summary|overview|background)\b/i,
  ],
  ['projects', /\bprojects?\b|\bwhat\b[^?]{0,30}\bbuilt\b/i],
  [
    'experience',
    /\b(?:experience|work\s+experience|work\s+history|employment|jobs?|internships?|career|roles?|positions?)\b|\b(?:where|who|what\s+company)\b[^?]{0,40}\bwork(?:s|ed|ing)?\b|\bworked\s+(?:at|for|as)\b|\b(?:current|previous|recent)\s+(?:job|role|position|company|employer)\b|\b(?:company|employer|organization|organisation|firm)\b/i,
  ],
  [
    'skills',
    /\b(?:skills?|technical\s+skills?|technologies|technology|tech\s+stack|tools?|frameworks?|programming\s+languages?)\b/i,
  ],
  [
    'certifications',
    /\b(?:certifications?|certificates?|achievements?|awards?|honou?rs?)\b/i,
  ],
];

function detectSectionIntent(question: string): LocalSectionKind | null {
  for (const [kind, pattern] of SECTION_INTENT_PATTERNS) {
    if (pattern.test(question)) return kind;
  }
  return null;
}

function chunkKind(chunk: LocalChunk): LocalSectionKind | null {
  if (chunk.sectionKind) return chunk.sectionKind;
  if (chunk.section) return headingKindOf(chunk.section);
  return null;
}

/** Quotable lines/sentences inside a chunk (the section heading is context, not an answer). */
function getChunkUnits(chunk: LocalChunk): string[] {
  const heading = chunk.section?.trim();
  const lines = chunk.content
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
  if (heading && lines[0] === heading) lines.shift();
  const units: string[] = [];
  for (const line of lines) {
    if (heading && line === heading) continue;
    const sentences = splitSentences(line);
    if (sentences.length <= 1) {
      units.push(line);
      continue;
    }
    const parts = sentences.filter((sentence) => chunk.content.includes(sentence));
    if (parts.length) units.push(...parts);
    else units.push(line);
  }
  return units;
}

function chunkTokensOf(chunk: LocalChunk): string[] {
  return getChunkUnits(chunk).flatMap((unit) => contentTokens(unit));
}

function quoteCandidates(unit: string): string[] {
  const trimmed = unit.trim();
  if (!trimmed) return [];
  if (trimmed.length <= MAX_QUOTE_CHARS) return [trimmed];
  const pieces: string[] = [];
  for (const sentence of splitSentences(trimmed)) {
    if (sentence.length <= MAX_QUOTE_CHARS) pieces.push(sentence);
    else pieces.push(...splitWordsToFit(sentence, MAX_QUOTE_CHARS));
  }
  return pieces.length ? pieces : splitWordsToFit(trimmed, MAX_QUOTE_CHARS);
}

function splitWordsToFit(text: string, maxChars: number): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  const pieces: string[] = [];
  let current: string[] = [];
  let length = 0;
  for (const word of words) {
    const nextLength = length + word.length + (current.length ? 1 : 0);
    if (current.length && nextLength > maxChars) {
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

function retrieveScoredChunks(
  document: LocalDocument,
  terms: string[],
  intentKind: LocalSectionKind | null,
): { scored: ScoredChunk[]; idf: Map<string, number>; queryPairs: string[] } {
  const empty = { scored: [], idf: new Map<string, number>(), queryPairs: [] };
  if (!terms.length || !document.chunks.length) return empty;

  const chunkTokens = document.chunks.map((chunk) => chunkTokensOf(chunk));
  const chunkCounts = chunkTokens.map(countValues);
  const lengths = chunkTokens.map((tokens) => tokens.length);
  const averageLength =
    lengths.reduce((total, length) => total + length, 0) / Math.max(1, lengths.length);
  const idf = new Map<string, number>();
  for (const term of terms) {
    let df = 0;
    for (const counts of chunkCounts) {
      if (counts.has(term)) df += 1;
    }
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
    if (matched.size < needed) return;
    const coverage = matched.size / terms.length;
    const length = lengths[index];
    let bm25 = 0;
    for (const term of matched) {
      const tf = counts.get(term) ?? 0;
      const denominator = tf + k1 * (1 - b + (b * length) / Math.max(1, averageLength));
      bm25 += (idf.get(term) ?? 0) * ((tf * (k1 + 1)) / denominator);
    }
    let score =
      bm25 + COVERAGE_WEIGHT * coverage + BIGRAM_WEIGHT * countBigramMatches(queryPairs, tokens);
    if (intentKind && chunkKind(chunk) === intentKind) score += SECTION_INTENT_BOOST;
    scored.push({ chunk, matched, coverage, score });
  });

  scored.sort(
    (left, right) =>
      right.score - left.score ||
      right.coverage - left.coverage ||
      left.chunk.page - right.chunk.page ||
      left.chunk.id - right.chunk.id,
  );
  return { scored, idf, queryPairs };
}

function isUrlLikeUnit(text: string): boolean {
  return /https?:\/\/|www\./i.test(text) || /^(?:github|linkedin|live\s+demo|demo|portfolio|website)\s*:/i.test(text);
}

function selectQuote(
  chunk: LocalChunk,
  queryTerms: string[],
  idf: Map<string, number>,
  queryPairs: string[],
): { quote: string; matched: Set<string>; coverage: number } {
  const units = getChunkUnits(chunk);
  let best: {
    quote: string;
    score: number;
    coverage: number;
    matched: Set<string>;
  } | null = null;

  for (const unit of units) {
    for (const candidate of quoteCandidates(unit)) {
      const quote = candidate.trim();
      if (quote.length < 2 || !chunk.content.includes(quote)) continue;
      const tokens = contentTokens(quote);
      const tokenSet = new Set(tokens);
      const matched = new Set(queryTerms.filter((term) => tokenSet.has(term)));
      if (!matched.size) continue;
      const coverage = matched.size / queryTerms.length;
      let score = 0;
      for (const term of matched) score += idf.get(term) ?? 1;
      score +=
        COVERAGE_WEIGHT * coverage +
        BIGRAM_WEIGHT * countBigramMatches(queryPairs, tokens) -
        quote.length * QUOTE_LENGTH_PENALTY;
      if (isUrlLikeUnit(quote)) score -= 3;
      if (
        !best ||
        score > best.score + 0.0001 ||
        (Math.abs(score - best.score) <= 0.0001 &&
          (coverage > best.coverage + 0.0001 ||
            (Math.abs(coverage - best.coverage) <= 0.0001 && quote.length < best.quote.length)))
      ) {
        best = { quote, score, coverage, matched };
      }
    }
  }

  if (best) return { quote: best.quote, matched: best.matched, coverage: best.coverage };
  const fallback = units[0] ?? chunk.content;
  return { quote: fallback, matched: new Set(), coverage: 0 };
}

// When the best quote is only a link (for example a project whose name appears in its URL),
// add the title line right above it so the answer has useful context.
function precedingTitleExtract(
  chunk: LocalChunk,
  quote: string,
): { chunk: LocalChunk; quote: string } | null {
  if (!isUrlLikeUnit(quote)) return null;
  const units = getChunkUnits(chunk);
  const index = units.indexOf(quote);
  if (index <= 0) return null;
  for (let offset = 1; offset <= 3 && index - offset >= 0; offset += 1) {
    const candidate = units[index - offset];
    if (candidate.length < 8 || isBulletLine(candidate) || isUrlLikeUnit(candidate)) continue;
    const fitted = quoteCandidates(candidate)[0]?.trim();
    if (fitted && chunk.content.includes(fitted)) return { chunk, quote: fitted };
  }
  return null;
}

function followingBulletExtract(
  document: LocalDocument,
  chunk: LocalChunk,
  quote: string,
): { chunk: LocalChunk; quote: string } | null {
  if (/[.!?]$/.test(quote)) return null;
  const direct = followingBulletQuote(chunk, quote);
  if (direct) return { chunk, quote: direct };
  const index = document.chunks.findIndex((candidate) => candidate.id === chunk.id);
  const next = index >= 0 ? document.chunks[index + 1] : undefined;
  if (!next || chunkKind(next) !== chunkKind(chunk)) return null;
  let checked = 0;
  for (const unit of getChunkUnits(next)) {
    checked += 1;
    if (checked > 4) break;
    if (!isBulletLine(unit)) continue;
    const fitted = quoteCandidates(unit)[0]?.trim();
    if (fitted && next.content.includes(fitted)) return { chunk: next, quote: fitted };
  }
  return null;
}

function followingBulletQuote(chunk: LocalChunk, quote: string): string | null {
  const units = getChunkUnits(chunk);
  const index = units.indexOf(quote);
  if (index < 0) return null;
  for (let offset = 1; offset <= 4 && index + offset < units.length; offset += 1) {
    const candidate = units[index + offset];
    if (!isBulletLine(candidate)) continue;
    const fitted = quoteCandidates(candidate)[0]?.trim();
    if (fitted && chunk.content.includes(fitted)) return fitted;
  }
  return null;
}

function searchExtracts(
  document: LocalDocument,
  terms: string[],
  intentKind: LocalSectionKind | null,
): AnswerExtract[] {
  const { scored, idf, queryPairs } = retrieveScoredChunks(document, terms, intentKind);
  const top = scored[0];
  if (!top) return [];

  const first = selectQuote(top.chunk, terms, idf, queryPairs);
  const extracts: AnswerExtract[] = [
    {
      chunk: top.chunk,
      quote: first.quote,
      score: top.score + COVERAGE_WEIGHT * first.coverage,
    },
  ];
  const preceding = precedingTitleExtract(top.chunk, first.quote);
  if (preceding) {
    extracts.push({
      chunk: preceding.chunk,
      quote: preceding.quote,
      score: Math.max(1, top.score * 0.8 + COVERAGE_WEIGHT * first.coverage),
    });
  }
  // A title/role/label line matched on its own: add the supporting bullet that follows it
  // in the same passage, so "what did I do at X" answers with the actual work too.
  if (extracts.length < 3) {
    const followUp = followingBulletExtract(document, top.chunk, first.quote);
    if (followUp) {
      extracts.push({
        chunk: followUp.chunk,
        quote: followUp.quote,
        score: Math.max(1, top.score * 0.75 + COVERAGE_WEIGHT * first.coverage),
      });
    }
  }
  const second = scored.find(
    (candidate) =>
      candidate.chunk.id !== top.chunk.id &&
      candidate.score >= top.score * 0.65 &&
      [...candidate.matched].some((term) => !top.matched.has(term)),
  );
  if (second && extracts.length < 3) {
    const quote = selectQuote(second.chunk, terms, idf, queryPairs);
    if (quote.quote !== first.quote) {
      extracts.push({
        chunk: second.chunk,
        quote: quote.quote,
        score: second.score + COVERAGE_WEIGHT * quote.coverage,
      });
    }
  }
  return extracts;
}

function answerFromSection(
  document: LocalDocument,
  kind: LocalSectionKind,
  question: string,
  startedAt: number,
): AskResponse | null {
  const preferred: Array<{ chunk: LocalChunk; unit: string }> = [];
  const all: Array<{ chunk: LocalChunk; unit: string }> = [];
  for (const chunk of document.chunks) {
    if (chunkKind(chunk) !== kind || looksLikeInjection(chunk.content)) continue;
    for (const unit of getChunkUnits(chunk)) {
      if (unit.length < 8) continue;
      const entry = { chunk, unit };
      all.push(entry);
      if (!/https?:\/\/|www\./i.test(unit)) preferred.push(entry);
    }
  }
  const pool = preferred.length ? preferred : all;
  const extracts: AnswerExtract[] = [];
  const seenQuotes = new Set<string>();
  let totalChars = 0;

  for (const entry of pool) {
    const quote = quoteCandidates(entry.unit)[0]?.trim();
    if (!quote || seenQuotes.has(quote) || !entry.chunk.content.includes(quote)) continue;
    if (extracts.length >= 2 && totalChars + quote.length > 720) continue;
    if (extracts.length >= 3) break;
    extracts.push({
      chunk: entry.chunk,
      quote,
      score: Math.max(0.2, 6.5 - extracts.length * 0.7),
    });
    seenQuotes.add(quote);
    totalChars += quote.length;
  }
  if (!extracts.length) return null;
  return buildAnswer(question, document, extracts, startedAt);
}

interface DocLine {
  text: string;
  chunk: LocalChunk;
}

type ContactField = 'email' | 'phone' | 'linkedin' | 'github' | 'portfolio' | 'location';

const NAME_QUESTION_PATTERN =
  /\b(?:my|your|his|her|their|full|candidate(?:'s)?|applicant(?:'s)?|author(?:'s)?|owner(?:'s)?)\s+name\b|\bwho\s+am\s+i\b|\bwho\s+(?:is|are)\s+(?:this|he|she|you|they|the\s+(?:candidate|applicant|author|owner))\b|\bwhose\s+(?:resume|cv|profile|document)\b|\bname\s+of\s+(?:the\s+)?(?:candidate|applicant|author|owner)\b/i;

const NAME_EXCLUDE_WORDS = new Set(
  `resume curriculum vitae cv biodata profile summary objective university college institute school
  department faculty office committee board policy report handbook syllabus notes assignment document
  corporation company limited ltd inc llc student software engineer engineering developer analyst
  intern manager designer consultant scientist technology technologies solutions services systems labs
  group technical skills professional experience education projects certifications achievements`
    .split(/\s+/)
    .filter(Boolean),
);

function documentLines(document: LocalDocument): DocLine[] {
  const lines: DocLine[] = [];
  for (const chunk of document.chunks) {
    for (const raw of chunk.content.split('\n')) {
      const text = raw.trim();
      if (text) lines.push({ text, chunk });
    }
  }
  return lines;
}

function likelyPersonName(text: string): string | null {
  const trimmed = text.replace(/^[•●▪◦‣·*-]\s+/, '').trim();
  if (trimmed.length < 4 || trimmed.length > 48) return null;
  if (/[@|:;/\\]|https?:\/\/|\d/.test(trimmed)) return null;
  if (/[()[\]{}]/.test(trimmed)) return null;
  if (headingKindOf(trimmed) !== null) return null;
  const words = trimmed.split(/\s+/);
  if (words.length < 2 || words.length > 4) return null;
  if (!words.every((word) => /^[A-Z][A-Za-z'’.-]*$/.test(word))) return null;
  if (!words.some((word) => word.replace(/[^A-Za-z]/g, '').length >= 2)) return null;
  const plain = words.map((word) => word.replace(/[^A-Za-z'’]/g, '').toLowerCase());
  if (plain.some((word) => NAME_EXCLUDE_WORDS.has(word))) return null;
  return trimmed;
}

function findNameExtract(lines: DocLine[]): AnswerExtract | null {
  const header = lines.slice(0, 20);
  for (const line of header) {
    const match = /(?:\bfull\s+name|\bname)\s*:\s*([^|\n]{2,70})/i.exec(line.text);
    if (!match) continue;
    const candidate = match[1].replace(/\s+/g, ' ').trim().replace(/[.,;]+$/, '');
    if (
      candidate.length >= 2 &&
      candidate.length <= 60 &&
      !/[@|:;\d]/.test(candidate) &&
      candidate.split(/\s+/).length <= 5 &&
      line.chunk.content.includes(candidate)
    ) {
      return { chunk: line.chunk, quote: candidate, score: 10 };
    }
  }
  for (const line of header) {
    const candidate = likelyPersonName(line.text);
    if (candidate && line.chunk.content.includes(candidate)) {
      return { chunk: line.chunk, quote: candidate, score: 10 };
    }
  }
  return null;
}

function validPhoneMatch(text: string): string | null {
  const matches = text.matchAll(/\+?\d[\d\s().-]{7,}\d/g);
  for (const match of matches) {
    const raw = match[0].trim();
    const digits = raw.replace(/\D/g, '');
    if (digits.length >= 10 && digits.length <= 13) return raw;
  }
  return null;
}

function extractContactField(field: ContactField, lines: DocLine[]): AnswerExtract | null {
  for (const line of lines) {
    let quote: string | null = null;
    if (field === 'email') {
      quote = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/.exec(line.text)?.[0] ?? null;
    } else if (field === 'phone') {
      quote = validPhoneMatch(line.text);
    } else if (field === 'linkedin') {
      const label = /\blinkedin\s*:\s*([^\s|,;]+)/i.exec(line.text);
      const url = /(?:https?:\/\/)?(?:[A-Za-z0-9-]+\.)?linkedin\.com\/[^\s|,;)]*/i.exec(
        line.text,
      );
      quote = (label?.[1] ?? url?.[0] ?? null)?.replace(/[.,;]+$/, '') ?? null;
      if (quote && !/linkedin/i.test(quote)) quote = null;
    } else if (field === 'github') {
      const label = /\bgithub\s*:\s*([^\s|,;]+)/i.exec(line.text);
      const url = /(?:https?:\/\/)?(?:www\.)?github\.com\/[^\s|,;)]*/i.exec(line.text);
      quote = (label?.[1] ?? url?.[0] ?? null)?.replace(/[.,;]+$/, '') ?? null;
      if (quote && !/github/i.test(quote)) quote = null;
    } else if (field === 'portfolio') {
      const label = /\b(?:portfolio|website|web\s*site|personal\s+site)\s*:\s*([^\s|,;]+)/i.exec(
        line.text,
      );
      if (label?.[1]) {
        quote = label[1].replace(/[.,;]+$/, '');
      } else if (/\b(?:portfolio|website|web\s*site)\b/i.test(line.text)) {
        const urls =
          line.text.match(
            /(?:https?:\/\/)?(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:\/[^\s|,;)]*)?/g,
          ) ?? [];
        quote = urls.find((url) => /portfolio|website/i.test(url)) ?? urls[0] ?? null;
      }
    } else if (field === 'location') {
      const label = /\b(?:address|location)\s*:\s*([^|\n;]+)/i.exec(line.text);
      if (label?.[1]) {
        quote = label[1].trim().replace(/[.,;]+$/, '');
      }
    }
    if (quote && quote.length >= 2 && line.chunk.content.includes(quote)) {
      return { chunk: line.chunk, quote, score: 10 };
    }
  }
  if (field === 'location') {
    for (const line of lines.slice(0, 12)) {
      for (const rawSegment of line.text.split('|')) {
        const segment = rawSegment.trim().replace(/[.,;]+$/, '');
        if (segment.length < 3 || segment.length > 80) continue;
        if (/[@\d]|https?:\/\/|www\.|:|\.com\b/i.test(segment)) continue;
        if (!/,/.test(segment) || !/[A-Za-z]{2}/.test(segment)) continue;
        if (line.chunk.content.includes(segment)) {
          return { chunk: line.chunk, quote: segment, score: 10 };
        }
      }
    }
  }
  return null;
}

function asksForDetails(question: string): boolean {
  if (
    /\b(?:what|which|who|where|give|show|tell|list|share|provide|find|mention|include|need|want|contact|reach)\b/i.test(
      question,
    )
  ) {
    return true;
  }
  if (/\bdoes\b[^?]*\bhave\b|\bdo\s+(?:you|i)\s+have\b/i.test(question)) return true;
  return rawTokens(question).length <= 2;
}

function detectContactFields(question: string): ContactField[] {
  const fields: ContactField[] = [];
  if (/\b(?:e-?mail|mail)\b/i.test(question)) fields.push('email');
  if (/\b(?:phone|mobile|telephone|cell|contact\s+number)\b/i.test(question)) fields.push('phone');
  if (/\blinked\s*in\b/i.test(question)) fields.push('linkedin');
  if (/\bgit\s*hub\b/i.test(question)) fields.push('github');
  if (/\b(?:portfolio|website|web\s*site|personal\s+site)\b/i.test(question)) fields.push('portfolio');
  if (/\bwhere\b[^?]*\b(?:live|based|located|from|stay)\b|\b(?:address|location|city|hometown)\b/i.test(question)) {
    fields.push('location');
  }
  return fields;
}

function tryEntityAnswer(
  document: LocalDocument,
  question: string,
  startedAt: number,
): AskResponse | null {
  const lines = documentLines(document);
  if (!lines.length) return null;

  if (NAME_QUESTION_PATTERN.test(question)) {
    const name = findNameExtract(lines);
    if (name) return buildAnswer(question, document, [name], startedAt);
  }

  if (!asksForDetails(question)) return null;
  const fields = detectContactFields(question);
  if (fields.length) {
    const extracts: AnswerExtract[] = [];
    const seen = new Set<string>();
    for (const field of fields) {
      const extract = extractContactField(field, lines);
      if (extract && !seen.has(extract.quote)) {
        extracts.push(extract);
        seen.add(extract.quote);
      }
    }
    if (extracts.length) return buildAnswer(question, document, extracts.slice(0, 4), startedAt);
  }

  if (/\b(?:contact|reach)\b/i.test(question)) {
    const extracts: AnswerExtract[] = [];
    const seen = new Set<string>();
    for (const line of lines) {
      if (extracts.length >= 3) break;
      if (seen.has(line.text) || !line.chunk.content.includes(line.text)) continue;
      const looksContact =
        /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|https?:\/\/|www\.|linkedin\.com|github\.com|\b(?:[A-Za-z0-9-]+\.)+(?:com|dev|io|org|net|edu)\b/i.test(
          line.text,
        ) ||
        validPhoneMatch(line.text) !== null ||
        /\b(?:contact|phone|email|address|portfolio|website)\s*:/i.test(line.text);
      if (!looksContact) continue;
      const quote = quoteCandidates(line.text)[0]?.trim();
      if (!quote || !line.chunk.content.includes(quote)) continue;
      extracts.push({ chunk: line.chunk, quote, score: 9 - extracts.length * 0.5 });
      seen.add(line.text);
    }
    if (extracts.length) return buildAnswer(question, document, extracts, startedAt);
  }
  return null;
}

function answerFromSearch(
  document: LocalDocument,
  terms: string[],
  intentKind: LocalSectionKind | null,
  question: string,
  startedAt: number,
): AskResponse | null {
  const extracts = searchExtracts(document, terms, intentKind);
  if (!extracts.length) return null;
  return buildAnswer(question, document, extracts, startedAt);
}

/**
 * Pure answer function over an already-parsed local document (exported for tests).
 */
export function answerFromLocalDocument(document: LocalDocument, question: string): AskResponse {
  const startedAt = performance.now();
  const trimmed = question.trim();
  if (!trimmed) return makeRefusal(trimmed, startedAt, document);

  // Transparent extractive shortcuts for common personal-document questions.
  const entity = tryEntityAnswer(document, trimmed, startedAt);
  if (entity) return entity;

  const fullTerms = questionTokens(trimmed);
  const sectionIntent = detectSectionIntent(trimmed);
  if (sectionIntent) {
    const intentTokens = INTENT_TOKENS[sectionIntent];
    const specificTerms = fullTerms.filter((term) => !intentTokens.has(term));
    if (!specificTerms.length) {
      const broad = answerFromSection(document, sectionIntent, trimmed, startedAt);
      if (broad) return broad;
      if (!fullTerms.length) return makeRefusal(trimmed, startedAt, document);
      return (
        answerFromSearch(document, fullTerms, null, trimmed, startedAt) ??
        makeRefusal(trimmed, startedAt, document)
      );
    }
    // Narrower questions like "projects using Python" keep their specific terms and boost
    // passages that belong to the matching section.
    const specific = answerFromSearch(
      document,
      specificTerms,
      sectionIntent,
      trimmed,
      startedAt,
    );
    if (specific) return specific;
    return (
      answerFromSearch(document, fullTerms, null, trimmed, startedAt) ??
      makeRefusal(trimmed, startedAt, document)
    );
  }

  if (!fullTerms.length) return makeRefusal(trimmed, startedAt, document);
  return (
    answerFromSearch(document, fullTerms, null, trimmed, startedAt) ??
    makeRefusal(trimmed, startedAt, document)
  );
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
      pages.push({ page: pageNumber, text });
    }
    return pages;
  } finally {
    await loadingTask.destroy().catch(() => undefined);
  }
}

function docxParagraphText(paragraph: Element): string {
  let text = '';
  const visit = (element: Element) => {
    for (const child of Array.from(element.children)) {
      const name = child.localName;
      if (name === 't') {
        text += child.textContent ?? '';
      } else if (name === 'tab') {
        text += ' ';
      } else if (name === 'br' || name === 'cr') {
        text += '\n';
      } else if (name !== 'instrText' && name !== 'delText' && name !== 'del') {
        visit(child);
      }
    }
  };
  visit(paragraph);
  return text;
}

function docxCellText(cell: Element): string {
  const parts: string[] = [];
  const visit = (element: Element) => {
    for (const child of Array.from(element.children)) {
      if (child.localName === 'p') {
        const text = docxParagraphText(child).replace(/\s+/g, ' ').trim();
        if (text) parts.push(text);
      } else if (child.localName !== 'tbl') {
        visit(child);
      }
    }
  };
  visit(cell);
  return parts.join(' ');
}

const MAX_DOCX_ENTRIES = 5000;
const MAX_DOCX_EXPANDED_BYTES = 50 * 1024 * 1024;

async function extractDocxPages(data: ArrayBuffer): Promise<LocalPage[]> {
  const { unzipSync, strFromU8 } = await import('fflate');
  let files: Record<string, Uint8Array>;
  try {
    let entries = 0;
    let expanded = 0;
    files = unzipSync(new Uint8Array(data), {
      filter: (file) => {
        entries += 1;
        expanded += file.originalSize;
        if (entries > MAX_DOCX_ENTRIES || expanded > MAX_DOCX_EXPANDED_BYTES) {
          throw new LocalFileError('This Word document expands too much to preview safely.');
        }
        return true;
      },
    });
  } catch (error) {
    if (error instanceof LocalFileError) throw error;
    throw new LocalFileError('This file does not look like a valid Word (.docx) document.');
  }
  const contentTypes = files['[Content_Types].xml'];
  const documentXml = files['word/document.xml'];
  if (!contentTypes || !documentXml) {
    throw new LocalFileError('This file does not look like a valid Word (.docx) document.');
  }
  const parsed = new DOMParser().parseFromString(strFromU8(documentXml), 'application/xml');
  if (parsed.getElementsByTagNameNS('*', 'parsererror').length > 0) {
    throw new LocalFileError('Could not read this Word document: the XML is malformed.');
  }

  const body = parsed.getElementsByTagNameNS('*', 'body')[0] ?? parsed.documentElement;
  const blocks: string[] = [];
  const processBlocks = (container: Element) => {
    for (const child of Array.from(container.children)) {
      const name = child.localName;
      if (name === 'p') {
        const text = docxParagraphText(child).trim();
        if (text) blocks.push(text);
      } else if (name === 'tbl') {
        for (const row of Array.from(child.children)) {
          if (row.localName !== 'tr') continue;
          const cells: string[] = [];
          let previous: string | null = null;
          for (const cell of Array.from(row.children)) {
            if (cell.localName !== 'tc') continue;
            const text = docxCellText(cell);
            // Merged cells can repeat the same text.
            if (text && text !== previous) cells.push(text);
            previous = text;
          }
          if (cells.length) blocks.push(cells.join(' | '));
        }
      } else if (name === 'sdt' || name === 'sdtContent' || name === 'customXml') {
        processBlocks(child);
      }
    }
  };
  processBlocks(body);
  const text = blocks.join('\n').trim();
  if (!text) {
    throw new LocalFileError('No selectable text was found in this Word document.');
  }
  // Word does not store fixed pagination, so DOCX content is cited as page 1 (matching backend).
  return [{ page: 1, text }];
}

const HTML_SKIP_TAGS = new Set(['script', 'style', 'noscript', 'template', 'svg']);
const HTML_BLOCK_TAGS = new Set([
  'address',
  'article',
  'aside',
  'blockquote',
  'br',
  'dd',
  'div',
  'dl',
  'dt',
  'figcaption',
  'figure',
  'footer',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'header',
  'hr',
  'li',
  'main',
  'nav',
  'ol',
  'p',
  'pre',
  'section',
  'table',
  'td',
  'th',
  'tr',
  'ul',
]);

function extractHtmlText(raw: string): string {
  const parsed = new DOMParser().parseFromString(raw, 'text/html');
  const parts: string[] = [];
  const visit = (node: Node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      parts.push(node.textContent ?? '');
      return;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const element = node as Element;
    const tag = element.tagName.toLowerCase();
    if (HTML_SKIP_TAGS.has(tag)) return;
    if (tag === 'br' || tag === 'hr') {
      parts.push('\n');
      return;
    }
    const block = HTML_BLOCK_TAGS.has(tag);
    for (const child of Array.from(element.childNodes)) visit(child);
    if (block) parts.push('\n');
  };
  if (parsed.body) visit(parsed.body);
  return parts.join('');
}

/** Validate, extract text, and chunk a PDF, DOCX, or text file entirely in the browser. */
export async function loadLocalDocument(file: File): Promise<LocalDocument> {
  if (!isSupportedUploadName(file.name)) {
    throw new LocalFileError(`Only ${SUPPORTED_TYPES_LABEL} files are supported.`);
  }
  if (file.size === 0) {
    throw new LocalFileError('The file is empty.');
  }
  if (file.size > MAX_LOCAL_FILE_BYTES) {
    throw new LocalFileError(`File is too large. The maximum size is ${MAX_UPLOAD_MB} MB.`);
  }

  const data = await file.arrayBuffer();
  const lowerName = file.name.toLowerCase();
  let pages: LocalPage[];
  if (lowerName.endsWith('.pdf')) {
    pages = await extractPdfPages(data);
  } else if (lowerName.endsWith('.docx')) {
    pages = await extractDocxPages(data);
  } else {
    const raw = decodeUtf8(data);
    const text =
      lowerName.endsWith('.html') || lowerName.endsWith('.htm') ? extractHtmlText(raw) : raw;
    pages = [{ page: 1, text }];
  }
  return buildLocalDocument(file.name, file.size, pages);
}
