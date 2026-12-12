// Typed-by-hand API client. Shapes mirror the FastAPI/OpenAPI models in api/citedrag/app.py.

/**
 * @typedef {{label:string,chunk_id:string,doc_id:string,doc_name:string,text:string,char_start:number,char_end:number,
 *   page:number|null,bm25_rank:number|null,dense_rank:number|null,rrf_score:number,fused_rank:number}} Source
 * @typedef {{text:string,citations:string[],verdict:string,content_share:number|null,entity_share:number|null,
 *   supporting_chunk:string|null,span:{start:number,end:number}|null,matched:Array<[number,number]>,
 *   rejected_citations:string[],reason:string}} Sentence
 * @typedef {{question:string,mode:string,model:string,abstained:boolean,abstain_message:string|null,grounded:boolean|null,
 *   answer_sentences:Sentence[],failing_sentences:Sentence[],rejected_citation_count:number,degraded:string|null,
 *   attempts:number,sources:Source[],timings:Record<string,number>}} AskResult
 */

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

export class ApiError extends Error {
  /** @param {"network"|"unavailable"|"invalid"|"notfound"|"server"} kind */
  constructor(kind, status, message, sources = []) {
    super(message);
    this.kind = kind;
    this.status = status;
    this.sources = sources;
  }
}

export function classifyStatus(status) {
  if (status === 0) return "network";
  if (status === 503) return "unavailable";
  if (status === 422 || status === 400) return "invalid";
  if (status === 404) return "notfound";
  return "server";
}

export function errorMessage(err) {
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

async function request(path, init = {}, timeoutMs = 130000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(API_URL + path, { ...init, signal: controller.signal });
  } catch {
    throw new ApiError("network", 0, "Network error");
  } finally {
    clearTimeout(timer);
  }
  let body = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    const detail = body && typeof body.detail === "string" ? body.detail : Array.isArray(body?.detail) ? "Invalid request." : "";
    throw new ApiError(classifyStatus(res.status), res.status, detail, body?.sources ?? []);
  }
  return body;
}

/** Validate and normalise an /ask response. Throws when required fields are missing. */
export function parseAskResponse(json) {
  if (!json || typeof json !== "object") throw new Error("Malformed response");
  for (const key of ["answer_sentences", "sources", "rejected_citation_count"]) {
    if (!(key in json)) throw new Error(`Malformed response: missing ${key}`);
  }
  return {
    ...json,
    answer_sentences: json.answer_sentences.map((s) => ({ ...s, matched: s.matched ?? [], rejected_citations: s.rejected_citations ?? [] })),
    failing_sentences: json.failing_sentences ?? [],
    degraded: json.degraded ?? null,
    abstained: Boolean(json.abstained),
    grounded: json.grounded ?? null,
  };
}

/** Keep already-retrieved sources visible when the model call fails. */
export function partialResult(question, sources) {
  return parseAskResponse({
    question, mode: "hybrid", model: "", abstained: false, abstain_message: null, grounded: null,
    answer_sentences: [], failing_sentences: [], rejected_citation_count: 0, degraded: null,
    attempts: 0, sources, timings: {},
  });
}

export const listDocs = () => request("/docs-list");
export const deleteDoc = (id) => request(`/docs/${encodeURIComponent(id)}`, { method: "DELETE" });
export const getChunk = (id) => request(`/chunks/${encodeURIComponent(id)}`);

export function uploadDoc(file) {
  const form = new FormData();
  form.append("file", file, file.name);
  return request("/ingest", { method: "POST", body: form });
}

export async function ask({ question, docIds, mode }) {
  const body = { question, mode };
  if (docIds && docIds.length) body.doc_ids = docIds;
  const json = await request("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return parseAskResponse(json);
}
