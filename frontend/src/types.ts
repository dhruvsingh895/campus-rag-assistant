export interface Health {
  status: string;
  database: string;
  documents: number;
  provider: string;
  llm_model: string;
  embed_model: string;
  retrieval_mode: string;
  rerank_enabled: boolean;
}

export interface DocumentItem {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  page_count: number;
  chunk_count: number;
  flagged_chunks: number;
  status: string;
  created_at: string;
}

export interface SourceItem {
  index: number;
  chunk_id: number;
  document_id: string;
  filename: string;
  page: number;
  passage: string;
  quote: string;
  score: number;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
}

export interface AskResponse {
  query_id: string;
  question: string;
  answer: string;
  answerable: boolean;
  refused: boolean;
  sources: SourceItem[];
  model: string;
  provider: string;
  retrieval_mode: string;
  latency_ms: number;
  retrieval_ms: number;
  generation_ms: number;
  usage: Usage;
}

export interface FeedbackResponse {
  id: string;
  query_id: string;
  helpful: boolean;
  comment: string | null;
  created_at: string;
}

export interface FeedbackPayload {
  query_id: string;
  helpful: boolean;
  comment?: string | null;
}
