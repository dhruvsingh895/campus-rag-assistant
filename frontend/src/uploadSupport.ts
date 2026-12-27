/** Document formats accepted by the live backend and the browser-only preview. */
export const ACCEPTED_EXTENSIONS = [
  '.pdf',
  '.docx',
  '.txt',
  '.md',
  '.csv',
  '.json',
  '.html',
  '.htm',
] as const;

export const ACCEPT_ATTRIBUTE = [
  ...ACCEPTED_EXTENSIONS,
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'text/plain',
  'text/markdown',
  'text/csv',
  'application/json',
  'text/html',
].join(',');

export const SUPPORTED_TYPES_LABEL = 'PDF, DOCX, TXT, MD, CSV, JSON, or HTML';

export function isSupportedUploadName(filename: string): boolean {
  const lower = filename.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((extension) => lower.endsWith(extension));
}
