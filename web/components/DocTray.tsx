"use client";

import { useRef } from "react";
import type { DocInfo } from "../lib/types";

function Icon({ name }: { name: "upload" | "close" }) {
  const paths = {
    upload: "M12 16V4m0 0L7 9m5-5 5 5M5 20h14",
    close: "M6 6l12 12M18 6 6 18",
  };
  return (
    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={paths[name]} />
    </svg>
  );
}

type Props = {
  docs: DocInfo[];
  filter: string[];
  onToggle: (id: string) => void;
  onUpload: (file: File) => void;
  onDelete: (id: string) => void;
  busy: boolean;
  notice: string | null;
};

export default function DocTray({ docs, filter, onToggle, onUpload, onDelete, busy, notice }: Props) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <section className="tray" aria-label="Documents">
      <div className="tray-row">
        <input
          ref={input}
          type="file"
          accept=".txt,.md,.pdf"
          className="sr-only"
          id="file-input"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) onUpload(file);
          }}
        />
        <label htmlFor="file-input" className={"btn" + (busy ? " is-disabled" : "")} aria-disabled={busy}>
          <Icon name="upload" /> {busy ? "Indexing…" : "Add document"}
        </label>
        <ul className="chips" aria-label="Filter by document">
          {docs.length === 0 && <li className="muted small">No documents yet. Accepts .txt, .md and .pdf up to 10 MB.</li>}
          {docs.map((d) => {
            const on = filter.includes(d.id);
            return (
              <li key={d.id} className={"chip" + (on ? " is-on" : "")}>
                <button type="button" aria-pressed={on} onClick={() => onToggle(d.id)} title={`${d.chunks} chunks`}>
                  {d.name}
                </button>
                <button type="button" className="chip-x" aria-label={`Remove ${d.name}`} onClick={() => onDelete(d.id)}>
                  <Icon name="close" />
                </button>
              </li>
            );
          })}
        </ul>
      </div>
      {filter.length > 0 && <p className="muted small">Searching {filter.length} selected document{filter.length === 1 ? "" : "s"} only.</p>}
      {notice && <p className="notice" role="status">{notice}</p>}
    </section>
  );
}
