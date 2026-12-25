import type { Health } from '../types';

interface HealthBadgeProps {
  health: Health | null;
  error: string | null;
}

export function HealthBadge({ health, error }: HealthBadgeProps) {
  if (health?.status === 'static-demo') {
    return (
      <div
        className="health health--demo"
        role="status"
        title="Static GitHub Pages showcase: recorded snapshot, no live backend"
      >
        <span className="health__dot" aria-hidden="true" />
        <span className="health__label">Static demo</span>
        <span className="health__details">
          recorded · {health.provider} · {health.llm_model} · {health.retrieval_mode} ·{' '}
          {health.documents} docs
        </span>
      </div>
    );
  }
  if (health) {
    return (
      <div className="health health--ok" role="status" title="Backend health check">
        <span className="health__dot" aria-hidden="true" />
        <span className="health__label">API online</span>
        <span className="health__details">
          {health.provider} · {health.llm_model} · {health.retrieval_mode}
          {health.rerank_enabled ? ' + rerank' : ''} · {health.documents} doc
          {health.documents === 1 ? '' : 's'}
        </span>
      </div>
    );
  }
  return (
    <div className="health health--down" role="status" title={error ?? 'Backend unreachable'}>
      <span className="health__dot" aria-hidden="true" />
      <span className="health__label">{error ? 'API offline' : 'Checking API…'}</span>
    </div>
  );
}
