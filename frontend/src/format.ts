export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export type DocumentKind = 'PDF' | 'DOCX' | 'TXT' | 'MD' | 'CSV' | 'JSON' | 'HTML';

export function documentKind(contentType: string, filename: string): DocumentKind {
  const type = contentType.toLowerCase();
  const name = filename.toLowerCase();
  if (type.includes('pdf') || name.endsWith('.pdf')) return 'PDF';
  if (type.includes('wordprocessingml') || name.endsWith('.docx')) return 'DOCX';
  if (type.includes('markdown') || name.endsWith('.md')) return 'MD';
  if (type.includes('csv') || name.endsWith('.csv')) return 'CSV';
  if (type.includes('json') || name.endsWith('.json')) return 'JSON';
  if (type.includes('html') || name.endsWith('.html') || name.endsWith('.htm')) return 'HTML';
  return 'TXT';
}
