// Pure helpers (no React, no DOM) so they can be tested with `node --test`.
// Types are described with JSDoc because the confirmed package list has no @types packages.

/** @typedef {{start:number,end:number}} Span */

export const VERDICT_STYLE = {
  supported: { label: "Supported", tone: "mint", strike: false },
  partial: { label: "Partly supported", tone: "amber", strike: false },
  rejected: { label: "Rejected", tone: "amber", strike: true },
  uncited: { label: "No citation", tone: "amber", strike: false },
  noclaim: { label: "Not a claim", tone: "muted", strike: false },
  unverified: { label: "Unverified", tone: "muted", strike: false },
};

/** @param {string} verdict */
export function verdictStyle(verdict) {
  return VERDICT_STYLE[verdict] ?? { label: String(verdict), tone: "muted", strike: false };
}

/**
 * Split chunk text into display segments from character offsets.
 * The text is only ever returned as plain strings, so markup inside a chunk stays inert.
 * @param {string} text
 * @param {Span|null} span
 * @param {Array<[number,number]>} matched
 * @returns {Array<{text:string, kind:"plain"|"span"|"match"}>}
 */
export function splitSegments(text, span, matched = []) {
  const n = text.length;
  const kinds = new Array(n).fill(0);
  const clamp = (v) => Math.max(0, Math.min(n, v));
  if (span) for (let i = clamp(span.start); i < clamp(span.end); i++) kinds[i] = 1;
  for (const [a, b] of matched) for (let i = clamp(a); i < clamp(b); i++) kinds[i] = 2;
  const names = ["plain", "span", "match"];
  const out = [];
  let start = 0;
  for (let i = 1; i <= n; i++) {
    if (i === n || kinds[i] !== kinds[start]) {
      if (i > start) out.push({ text: text.slice(start, i), kind: names[kinds[start]] });
      start = i;
    }
  }
  return out;
}

/** Wording of the one-line summary under the answer. */
export function summaryLine(sentences, rejectedCount) {
  const n = sentences.length;
  if (n === 0) return "No claims to verify.";
  const ok = sentences.filter((s) => s.verdict === "supported").length;
  let line = `${ok} of ${n} claim${n === 1 ? "" : "s"} supported`;
  if (rejectedCount > 0) line += ` · ${rejectedCount} citation${rejectedCount === 1 ? "" : "s"} rejected`;
  return line;
}

/** Width (0-100) of a rank bar: rank 1 is full, deeper ranks shrink; null means "not found". */
export function rankBarWidth(rank, depth = 50) {
  if (rank === null || rank === undefined) return 0;
  return Math.max(6, Math.round(100 * (1 - (rank - 1) / depth)));
}

/** Width (0-100) of the fused-score bar relative to the best possible score (rank 1 in both lists). */
export function rrfBarWidth(score, k = 60, lists = 2) {
  const best = lists / (k + 1);
  return Math.max(0, Math.min(100, Math.round((score / best) * 100)));
}

/** Percentage string for a 0-1 share, or an em dash. */
export function pct(share) {
  return share === null || share === undefined ? "—" : `${Math.round(share * 100)}%`;
}

/**
 * Geometry for the claim-to-span line. Rects are {left,top,right,bottom,width,height}.
 * A rejected claim's line stops short of the target.
 */
export function lineGeometry(claim, target, container, verdict) {
  const x1 = claim.right - container.left;
  const y1 = claim.top + claim.height / 2 - container.top;
  let x2 = target.left - container.left;
  const y2 = target.top + target.height / 2 - container.top;
  const stopShort = verdict === "rejected" || verdict === "uncited";
  if (stopShort) x2 = x1 + (x2 - x1) * 0.6;
  return { x1, y1, x2, y2, stopShort };
}
