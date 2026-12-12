// Typed API client. Shapes live in ./types.ts and mirror api/citedrag/app.py.
import type { AskResult, DocInfo, Source } from "./types.ts";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

export type ApiErrorKind = "network" | "unavailable" | "invalid" | "notfound" | "server";

export class ApiError extends Error {
  kind: ApiErrorKind;
  status: number;
  sources: Source[];

  constructor(kind: ApiErrorKind, status: number, message: string, sources: Source[] = []) {
    super(message);
    this.kind = kind;
    this.status = status;
    this.sources = sources;
  }
}

export function classifyStatus(status: number): ApiErrorKind {
  if (status === 0) return "network";
  if (status === 503) return "unavailable";
  if (status === 422 || status === 400) return "invalid";
  if (status === 404) return "notfound";
  return "server";
}

export function errorMessage(err: unknown): string {
  if (!(err instanceof ApiError)) return "Something unexpected went wrong. Try again.";
  switch (err.kind) {
    case "network":
      return `Can't reach the API at ${API_URL}. Start it with "make serve" and reload.`;
    case "unavailable":
      return "Model unreachable. Retrieval still works.";
    case "invalid":
      return err.message || "That input was not accepted.";
    case "notfound":
      return "That item no longer exists.";
    default:
      return "The service hit an error. Try again.";
  }
}

async function request<T = unknown>(path: string, init: RequestInit = {}, timeoutMs = 130000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(API_URL + path, { ...init, signal: controller.signal });
  } catch {
    throw new ApiError("network", 0, "Network error");
  } finally {
    clearTimeout(timer);
  }
  let body: any = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    const detail = body && typeof body.detail === "string" ? body.detail : Array.isArray(body?.detail) ? "Invalid request." : "";
    throw new ApiError(classifyStatus(res.status), res.status, detail, body?.sources ?? []);
  }
  return body as T;
}

/** Validate and normalise an /ask response. Throws when required fields are missing. */
export function parseAskResponse(json: any): AskResult {
  if (!json || typeof json !== "object") throw new Error("Malformed response");
  for (const key of ["answer_sentences", "sources", "rejected_citation_count"]) {
    if (!(key in json)) throw new Error(`Malformed response: missing ${key}`);
  }
  return {
    ...json,
    answer_sentences: json.answer_sentences.map((s: any) => ({ ...s, matched: s.matched ?? [], rejected_citations: s.rejected_citations ?? [] })),
    failing_sentences: json.failing_sentences ?? [],
    degraded: json.degraded ?? null,
    abstained: Boolean(json.abstained),
    grounded: json.grounded ?? null,
  } as AskResult;
}

/** Keep already-retrieved sources visible when the model call fails. */
export function partialResult(question: string, sources: Source[]): AskResult {
  return parseAskResponse({
    question, mode: "hybrid", model: "", abstained: false, abstain_message: null, grounded: null,
    answer_sentences: [], failing_sentences: [], rejected_citation_count: 0, degraded: null,
    attempts: 0, sources, timings: {},
  });
}

export const listDocs = () => request<DocInfo[]>("/docs-list");
export const deleteDoc = (id: string) => request(`/docs/${encodeURIComponent(id)}`, { method: "DELETE" });
export const getChunk = (id: string) => request(`/chunks/${encodeURIComponent(id)}`);

export function uploadDoc(file: File) {
  const form = new FormData();
  form.append("file", file, file.name);
  return request<{ name: string; dense_indexed?: boolean }>("/ingest", { method: "POST", body: form });
}

export async function ask({ question, docIds, mode }: { question: string; docIds?: string[]; mode: string }): Promise<AskResult> {
  const body: Record<string, unknown> = { question, mode };
  if (docIds && docIds.length) body.doc_ids = docIds;
  const json = await request("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return parseAskResponse(json);
}
