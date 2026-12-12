"use client";

import { useState } from "react";

type Props = {
  onAsk: (args: { question: string; mode: string }) => void;
  disabled: boolean;
  loading: boolean;
};

export default function AskBar({ onAsk, disabled, loading }: Props) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("hybrid");
  return (
    <form
      className="askbar"
      onSubmit={(e) => {
        e.preventDefault();
        const q = question.trim();
        if (q) onAsk({ question: q, mode });
      }}
    >
      <label className="sr-only" htmlFor="question">Question</label>
      <input
        id="question"
        value={question}
        maxLength={1000}
        onChange={(e) => setQuestion(e.target.value)}
        placeholder="Ask about your documents"
        autoComplete="off"
      />
      <label className="sr-only" htmlFor="mode">Retrieval mode</label>
      <select id="mode" value={mode} onChange={(e) => setMode(e.target.value)}>
        <option value="hybrid">Hybrid (BM25 + FAISS)</option>
        <option value="bm25">BM25 only</option>
        <option value="dense">FAISS only</option>
      </select>
      <button type="submit" className="btn primary" disabled={disabled || loading || !question.trim()}>
        {loading ? "Retrieving…" : "Ask"}
      </button>
    </form>
  );
}
