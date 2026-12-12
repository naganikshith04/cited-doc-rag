"use client";

import type { RefObject } from "react";
import { isOrphan, pct, rankBarWidth, rrfBarWidth, splitSegments, verdictStyle } from "../lib/helpers";
import type { Sentence, Source } from "../lib/types";

function Bar({ label, width, value }: { label: string; width: number; value: string }) {
  return (
    <div className="bar-row">
      <span className="bar-label">{label}</span>
      <span className="bar"><span className="bar-fill" style={{ width: `${width}%` }} /></span>
      <span className="bar-value mono">{value}</span>
    </div>
  );
}

function SourceCard({ source, active, onPick }: { source: Source; active: boolean; onPick: (id: string) => void }) {
  const moved = `BM25 ${source.bm25_rank ?? "—"} · FAISS ${source.dense_rank ?? "—"} → fused ${source.fused_rank}`;
  return (
    <li>
      <button type="button" className={"source" + (active ? " is-active" : "")} aria-pressed={active} onClick={() => onPick(source.chunk_id)}>
        <span className="source-head">
          <code className="mono">{source.chunk_id}</code>
          <span className="muted small">{source.doc_name}{source.page ? ` · p.${source.page}` : ""}</span>
        </span>
        <Bar label="BM25" width={rankBarWidth(source.bm25_rank)} value={source.bm25_rank === null ? "—" : `#${source.bm25_rank}`} />
        <Bar label="FAISS" width={rankBarWidth(source.dense_rank)} value={source.dense_rank === null ? "—" : `#${source.dense_rank}`} />
        <Bar label="RRF" width={rrfBarWidth(source.rrf_score)} value={source.rrf_score.toFixed(4)} />
        <span className="moved small muted">{moved}</span>
      </button>
    </li>
  );
}

type Props = {
  sources: Source[];
  activeSource: Source | null;
  sentence: Sentence | null;
  spanRef: RefObject<HTMLElement | null>;
  panelRef: RefObject<HTMLDivElement | null>;
  onPick: (id: string) => void;
};

export default function SpecimenPane({ sources, activeSource, sentence, spanRef, panelRef, onPick }: Props) {
  const showSpan = Boolean(sentence && sentence.span && sentence.supporting_chunk === activeSource?.chunk_id);
  const segments = activeSource
    ? splitSegments(activeSource.text, showSpan && sentence ? sentence.span : null, showSpan && sentence ? sentence.matched : [])
    : [];
  let firstMarked = -1;
  segments.forEach((s, i) => { if (firstMarked < 0 && s.kind !== "plain") firstMarked = i; });
  let matchIndex = 0;
  const style = sentence ? verdictStyle(sentence.verdict) : null;
  const orphan = sentence
    ? isOrphan(sentence.citations, sources.map((s) => s.chunk_id))
    : false;

  return (
    <aside className="pane specimen" aria-label="Source specimen">
      <div className="slide" ref={panelRef}>
        {!activeSource && <p className="muted">Sources appear here once you ask a question.</p>}
        {activeSource && (
          <>
            <div className="slide-head">
              <code className="mono">{activeSource.chunk_id}</code>
              <span className="muted small">{activeSource.doc_name} · chars {activeSource.char_start}–{activeSource.char_end}</span>
            </div>
            <p className="slide-text mono" tabIndex={0} aria-label="Source text">
              {segments.map((seg, i) => {
                if (seg.kind === "plain") return <span key={i}>{seg.text}</span>;
                const ref = i === firstMarked ? (spanRef as RefObject<HTMLElement | null>) : undefined;
                if (seg.kind === "match") {
                  const delay = 120 + matchIndex++ * 45;
                  return <mark key={i} ref={ref} className="match" style={{ animationDelay: `${delay}ms` }}>{seg.text}</mark>;
                }
                return <mark key={i} ref={ref} className="span">{seg.text}</mark>;
              })}
            </p>
          </>
        )}
        {sentence && style && (
          <div className={`gauge tone-${style.tone}`}>
            <div className="gauge-head">
              <strong>{style.label}</strong>
              {orphan && <span className="muted small">The cited chunk was not among the retrieved sources.</span>}
            </div>
            <Bar label="Words" width={Math.round((sentence.content_share ?? 0) * 100)} value={pct(sentence.content_share)} />
            <Bar label="Figures" width={Math.round((sentence.entity_share ?? 0) * 100)} value={pct(sentence.entity_share)} />
            {sentence.reason && <p className="small">{sentence.reason}</p>}
          </div>
        )}
      </div>
      {sources.length > 0 && (
        <ul className="sources" aria-label="Retrieved sources">
          {sources.map((s) => (
            <SourceCard key={s.chunk_id} source={s} active={activeSource?.chunk_id === s.chunk_id} onPick={onPick} />
          ))}
        </ul>
      )}
    </aside>
  );
}
