"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import AnswerPane from "../components/AnswerPane";
import AskBar from "../components/AskBar";
import DocTray from "../components/DocTray";
import SpecimenPane from "../components/SpecimenPane";
import { ApiError, ask, deleteDoc, errorMessage, listDocs, partialResult, uploadDoc } from "../lib/api";
import { lineGeometry } from "../lib/helpers";
import type { AskResult, DocInfo } from "../lib/types";

type Line = ReturnType<typeof lineGeometry>;

export default function Page() {
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [filter, setFilter] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState<AskResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [claim, setClaim] = useState<number | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [line, setLine] = useState<Line | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const claimRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const spanRef = useRef<HTMLElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);

  const refresh = useCallback(async () => {
    try {
      setDocs(await listDocs());
    } catch (e) {
      setNotice(errorMessage(e));
    }
  }, []);
  useEffect(() => {
    refresh();
  }, [refresh]);

  async function onUpload(file: File) {
    setBusy(true);
    setNotice(null);
    try {
      const out = await uploadDoc(file);
      if (!out.dense_indexed) setNotice(`${out.name} is searchable by keyword only. The embedding model was unreachable.`);
      await refresh();
    } catch (e) {
      setNotice(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  async function onDelete(id: string) {
    try {
      await deleteDoc(id);
      setFilter((f) => f.filter((x) => x !== id));
      await refresh();
    } catch (e) {
      setNotice(errorMessage(e));
    }
  }

  async function onAsk({ question, mode }: { question: string; mode: string }) {
    setStatus("loading");
    setResult(null);
    setError(null);
    setClaim(null);
    setPicked(null);
    claimRefs.current = [];
    try {
      setResult(await ask({ question, docIds: filter, mode }));
      setStatus("done");
    } catch (e) {
      if (e instanceof ApiError && e.kind === "unavailable" && e.sources.length) setResult(partialResult(question, e.sources));
      setError(errorMessage(e));
      setStatus("error");
    }
  }

  const sources = result?.sources ?? [];
  const sentence = claim !== null ? result?.answer_sentences[claim] ?? null : null;
  const claimChunk = sentence ? sentence.supporting_chunk || sentence.citations.find((c) => sources.some((s) => s.chunk_id === c)) || null : null;
  const activeId = claimChunk ?? picked ?? sources[0]?.chunk_id ?? null;
  const activeSource = sources.find((s) => s.chunk_id === activeId) ?? null;

  useLayoutEffect(() => {
    function measure() {
      const claimEl = claim !== null ? claimRefs.current[claim] : null;
      const target = spanRef.current || panelRef.current;
      if (!claimEl || !target || !stageRef.current || window.innerWidth < 900) {
        setLine(null);
        return;
      }
      setLine(lineGeometry(claimEl.getBoundingClientRect(), target.getBoundingClientRect(), stageRef.current.getBoundingClientRect(), sentence?.verdict));
    }
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [claim, result, activeId, sentence]);

  return (
    <main className="app">
      <header className="top">
        <h1 className="brand">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <circle cx="12" cy="12" r="8" />
            <path d="M8 12.5l3 3 5-6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          Assay
        </h1>
        <DocTray
          docs={docs}
          filter={filter}
          busy={busy}
          notice={notice}
          onUpload={onUpload}
          onDelete={onDelete}
          onToggle={(id) => setFilter((f) => (f.includes(id) ? f.filter((x) => x !== id) : [...f, id]))}
        />
        <AskBar onAsk={onAsk} disabled={docs.length === 0} loading={status === "loading"} />
      </header>
      <div className="stage" ref={stageRef}>
        <AnswerPane
          docsCount={docs.length}
          status={status}
          result={result}
          error={error}
          selected={claim}
          onSelect={(i) => {
            setClaim(i);
            setPicked(null);
          }}
          claimRefs={claimRefs}
        />
        <SpecimenPane
          sources={sources}
          activeSource={activeSource}
          sentence={sentence}
          spanRef={spanRef}
          panelRef={panelRef}
          onPick={(id) => {
            setPicked(id);
            setClaim(null);
          }}
        />
        {line && (
          <svg className="link-layer" aria-hidden="true">
            <path
              key={`${claim}-${activeId}`}
              className={"link" + (line.stopShort ? " is-rejected" : "")}
              pathLength={1}
              d={`M ${line.x1} ${line.y1} C ${line.x1 + 60} ${line.y1}, ${line.x2 - 60} ${line.y2}, ${line.x2} ${line.y2}`}
            />
            <circle className={"link-end" + (line.stopShort ? " is-rejected" : "")} cx={line.x2} cy={line.y2} r="4" />
          </svg>
        )}
      </div>
    </main>
  );
}
