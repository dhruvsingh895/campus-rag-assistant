import { useEffect, useRef } from 'react';
import type { SourceItem } from '../types';

interface SourceCardProps {
  source: SourceItem;
  active: boolean;
  onSelect: (index: number) => void;
  elementId: string;
}

export function SourceCard({ source, active, onSelect, elementId }: SourceCardProps) {
  const ref = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (active && ref.current?.scrollIntoView) {
      ref.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [active]);

  return (
    <article
      id={elementId}
      ref={ref}
      className={`source-card${active ? ' source-card--active' : ''}`}
      aria-label={`Source ${source.index}: ${source.filename}, page ${source.page}`}
      onClick={() => onSelect(source.index)}
    >
      <header className="source-card__header">
        <span className="citation-badge">[{source.index}]</span>
        <div className="source-card__file">
          <span className="source-card__name">{source.filename}</span>
          <span className="source-card__meta">
            Page {source.page} · score {source.score.toFixed(4)}
          </span>
        </div>
      </header>
      <blockquote className="source-card__quote">{source.quote}</blockquote>
      <details className="source-card__passage" onClick={(event) => event.stopPropagation()}>
        <summary>Full passage</summary>
        <p>{source.passage}</p>
      </details>
    </article>
  );
}
