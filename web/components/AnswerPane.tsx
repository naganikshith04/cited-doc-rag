"use client";

import type { KeyboardEvent, MutableRefObject, ReactNode } from "react";
import { summaryLine, verdictStyle } from "../lib/helpers";
import type { AskResult } from "../lib/types";

function FusionLoader() {
  return (
    <div className="loader" role="status" aria-live="polite">
      <p className="loader-static">Retrieving…</p>
      <div className="lanes" aria-hidden="true">
        {["BM25", "FAISS"].map((name, lane) => (
          <div className="lane" key={name}>
            <span className="lane-name">{name}</span>
            <span className="track">
              {[0, 1, 2, 3].map((i) => (
                <span key={i} className="dot" style={{ animationDelay: `${i * 180 + lane * 90}ms` }} />
              ))}
            </span>
          </div>
        ))}
        <div className="fused">
          <span className="lane-name">Fused</span>
          {[0, 1, 2].map((i) => (
            <span key={i} className="fused-bar" style={{ animationDelay: `${600 + i * 120}ms`, width: `${90 - i * 20}%` }} />
          ))}
        </div>
      </div>
    </div>
  );
}

function Banner({ children }: { children: ReactNode }) {
  return <p className="banner" role="status">{children}</p>;
}

type Props = {
  docsCount: number;
  status: string;
  result: AskResult | null;
  error: string | null;
  selected: number | null;
  onSelect: (i: number) => void;
  claimRefs: MutableRefObject<Array<HTMLButtonElement | null>>;
};

export default function AnswerPane({ docsCount, status, result, error, selected, onSelect, claimRefs }: Props) {
  const sentences = result?.answer_sentences ?? [];

  function onKeyDown(e: KeyboardEvent<HTMLOListElement>) {
    const keys: Record<string, number> = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
    if (!(e.key in keys)) return;
    const idx = claimRefs.current.indexOf(document.activeElement as HTMLButtonElement);
    if (idx < 0) return;
    const next = claimRefs.current[idx + keys[e.key]];
    if (next) {
      e.preventDefault();
      next.focus();
    }
  }

  let body: ReactNode = null;
  if (status === "loading") body = <FusionLoader />;
  else if (docsCount === 0 && status === "idle") {
    body = (
      <div className="empty">
        <h2>Load a document.</h2>
        <p className="muted">Everything stays on this machine.</p>
      </div>
    );
  } else if (status === "idle") {
    body = (
      <div className="empty">
        <h2>Ask a question.</h2>
        <p className="muted">Each claim in the answer is checked against the chunk it cites.</p>
      </div>
    );
  } else if (result) {
    body = (
      <>
        {result.degraded === "bm25_only" && <Banner>Answered from one retriever only (BM25). The embedding model was unreachable.</Banner>}
        {result.degraded === "dense_only" && <Banner>Answered from one retriever only (FAISS).</Banner>}
        {error && <Banner>{error}</Banner>}
        {result.abstained && (
          <div className="abstain">
            <h2>{result.abstain_message || "Insufficient evidence."}</h2>
            <p className="muted">The model declined to answer rather than guess. The retrieved sources are on the right.</p>
          </div>
        )}
        {sentences.length > 0 && (
          <>
            <p className="summary">{summaryLine(sentences, result.rejected_citation_count)}</p>
            {result.grounded === false && (
              <Banner>Not fully grounded after {result.attempts} attempt{result.attempts === 1 ? "" : "s"}. Failing claims are marked, not hidden.</Banner>
            )}
            <ol className="claims" onKeyDown={onKeyDown} aria-label="Answer claims">
              {sentences.map((s, i) => {
                const style = verdictStyle(s.verdict);
                return (
                  <li key={i} className="claim-in" style={{ animationDelay: `${Math.min(i, 8) * 60}ms` }}>
                    <button
                      type="button"
                      ref={(el) => { claimRefs.current[i] = el; }}
                      className={`claim tone-${style.tone}`}
                      aria-pressed={selected === i}
                      onClick={() => onSelect(i)}
                    >
                      {s.text}
                    </button>
                    <span className="verdict">{style.label}</span>
                    {s.citations.map((c) => (
                      <code key={c} className={"cite" + (s.rejected_citations.includes(c) ? " cite-bad" : "")}>
                        {s.rejected_citations.includes(c) ? <s>{c}</s> : c}
                      </code>
                    ))}
                  </li>
                );
              })}
            </ol>
            {selected !== null && sentences[selected] && sentences[selected].reason && (
              <p className="reason">{sentences[selected].reason}</p>
            )}
          </>
        )}
        {sentences.length === 0 && !result.abstained && status === "error" && (
          <p className="muted">No answer was produced. The sources that were retrieved are still shown.</p>
        )}
      </>
    );
  } else if (status === "error") {
    body = <Banner>{error}</Banner>;
  }

  return (
    <section className="pane answer" aria-label="Answer">
      <p className="sr-only" aria-live="polite">
        {status === "done" && result ? summaryLine(sentences, result.rejected_citation_count) : ""}
      </p>
      {body}
    </section>
  );
}
