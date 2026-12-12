// Pure helpers (no React, no DOM) so they can be tested with `node --test`.
import type { Offsets, Rect, Segment, Span, Tone } from "./types.ts";

export type VerdictStyle = { label: string; tone: Tone; strike: boolean };

export const VERDICT_STYLE: Record<string, VerdictStyle> = {
  supported: { label: "Supported", tone: "mint", strike: false },
  partial: { label: "Partly supported", tone: "amber", strike: false },
  rejected: { label: "Rejected", tone: "amber", strike: true },
  uncited: { label: "No citation", tone: "amber", strike: false },
  noclaim: { label: "Not a claim", tone: "muted", strike: false },
  unverified: { label: "Unverified", tone: "muted", strike: false },
};

export function verdictStyle(verdict: string): VerdictStyle {
  return VERDICT_STYLE[verdict] ?? { label: String(verdict), tone: "muted", strike: false };
}

/**
 * Split chunk text into display segments from character offsets.
 * The text is only ever returned as plain strings, so markup inside a chunk stays inert.
 */
export function splitSegments(text: string, span: Span | null, matched: Offsets = []): Segment[] {
  const n = text.length;
  const kinds: number[] = new Array(n).fill(0);
  const clamp = (v: number) => Math.max(0, Math.min(n, v));
  if (span) for (let i = clamp(span.start); i < clamp(span.end); i++) kinds[i] = 1;
  for (const [a, b] of matched) for (let i = clamp(a); i < clamp(b); i++) kinds[i] = 2;
  const names: Segment["kind"][] = ["plain", "span", "match"];
  const out: Segment[] = [];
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
export function summaryLine(sentences: Array<{ verdict: string }>, rejectedCount: number): string {
  const n = sentences.length;
  if (n === 0) return "No claims to verify.";
  const ok = sentences.filter((s) => s.verdict === "supported").length;
  let line = `${ok} of ${n} claim${n === 1 ? "" : "s"} supported`;
  if (rejectedCount > 0) line += ` · ${rejectedCount} citation${rejectedCount === 1 ? "" : "s"} rejected`;
  return line;
}

/** Width (0-100) of a rank bar: rank 1 is full, deeper ranks shrink; null means "not found". */
export function rankBarWidth(rank: number | null | undefined, depth = 50): number {
  if (rank === null || rank === undefined) return 0;
  return Math.max(6, Math.round(100 * (1 - (rank - 1) / depth)));
}

/** Width (0-100) of the fused-score bar relative to the best possible score (rank 1 in both lists). */
export function rrfBarWidth(score: number, k = 60, lists = 2): number {
  const best = lists / (k + 1);
  return Math.max(0, Math.min(100, Math.round((score / best) * 100)));
}

/** Percentage string for a 0-1 share, or an em dash. */
export function pct(share: number | null | undefined): string {
  return share === null || share === undefined ? "—" : `${Math.round(share * 100)}%`;
}

/**
 * True when a sentence cites chunk IDs and none of them is among the retrieved sources.
 * A sentence with no citation, or with a retrieved-but-unsupported citation, is not an orphan.
 */
export function isOrphan(citations: string[], sourceIds: string[]): boolean {
  return citations.length > 0 && citations.every((c) => !sourceIds.includes(c));
}

/**
 * Geometry for the claim-to-span line.
 * A rejected claim's line stops short of the target.
 */
export function lineGeometry(
  claim: Pick<Rect, "right" | "top" | "height">,
  target: Pick<Rect, "left" | "top" | "height">,
  container: Pick<Rect, "left" | "top">,
  verdict?: string,
) {
  const x1 = claim.right - container.left;
  const y1 = claim.top + claim.height / 2 - container.top;
  let x2 = target.left - container.left;
  const y2 = target.top + target.height / 2 - container.top;
  const stopShort = verdict === "rejected" || verdict === "uncited";
  if (stopShort) x2 = x1 + (x2 - x1) * 0.6;
  return { x1, y1, x2, y2, stopShort };
}
