// Shapes mirror the FastAPI/OpenAPI models in api/citedrag/app.py.

export type Span = { start: number; end: number };
export type Offsets = Array<[number, number]>;

export type Source = {
  label?: string;
  chunk_id: string;
  doc_id: string;
  doc_name: string;
  text: string;
  char_start: number;
  char_end: number;
  page: number | null;
  bm25_rank: number | null;
  dense_rank: number | null;
  rrf_score: number;
  fused_rank: number;
};

export type Sentence = {
  text: string;
  citations: string[];
  verdict: string;
  content_share: number | null;
  entity_share: number | null;
  supporting_chunk: string | null;
  span: Span | null;
  matched: Offsets;
  rejected_citations: string[];
  reason: string;
};

export type AskResult = {
  question: string;
  mode: string;
  model: string;
  abstained: boolean;
  abstain_message: string | null;
  grounded: boolean | null;
  answer_sentences: Sentence[];
  failing_sentences: Sentence[];
  rejected_citation_count: number;
  degraded: string | null;
  attempts: number;
  sources: Source[];
  timings: Record<string, number>;
};

export type DocInfo = { id: string; name: string; chunks: number };

export type Segment = { text: string; kind: "plain" | "span" | "match" };

export type Rect = { left: number; top: number; right: number; bottom: number; width: number; height: number };

export type Tone = "mint" | "amber" | "muted";
