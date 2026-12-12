import test from "node:test";
import assert from "node:assert/strict";
import {
  splitSegments, verdictStyle, summaryLine, rankBarWidth, rrfBarWidth, lineGeometry, pct, isOrphan,
} from "./helpers.js";
import { classifyStatus, errorMessage, parseAskResponse, ApiError, partialResult } from "./api.js";

test("splitSegments covers the whole text and marks span and matched words", () => {
  const text = "Alpha beta gamma delta.";
  const segs = splitSegments(text, { start: 6, end: 22 }, [[11, 16]]);
  assert.equal(segs.map((s) => s.text).join(""), text);
  assert.deepEqual(segs.map((s) => s.kind), ["plain", "span", "match", "span", "plain"]);
  assert.equal(segs[2].text, "gamma");
});

test("isOrphan is true only when every citation is outside the retrieved sources", () => {
  assert.equal(isOrphan(["x1"], ["a", "b"]), true);
  assert.equal(isOrphan(["x1", "x2"], ["a", "b"]), true);
  assert.equal(isOrphan(["x1", "a"], ["a", "b"]), false);
  assert.equal(isOrphan(["a"], ["a", "b"]), false);
  assert.equal(isOrphan([], ["a"]), false);
  assert.equal(isOrphan(["x1"], []), true);
});

test("HTML in a chunk stays a plain string", () => {
  const text = "<script>alert(1)</script> and <b>bold</b>";
  const segs = splitSegments(text, { start: 0, end: 8 }, []);
  assert.equal(segs.map((s) => s.text).join(""), text);
  assert.ok(segs.every((s) => typeof s.text === "string"));
  assert.equal(segs[0].text, "<script>");
});

test("splitSegments clamps out-of-range offsets and handles empty text", () => {
  assert.deepEqual(splitSegments("", null, []), []);
  const segs = splitSegments("abc", { start: -5, end: 99 }, []);
  assert.deepEqual(segs, [{ text: "abc", kind: "span" }]);
});

test("verdict styles", () => {
  assert.equal(verdictStyle("supported").tone, "mint");
  assert.equal(verdictStyle("partial").tone, "amber");
  assert.equal(verdictStyle("rejected").strike, true);
  assert.equal(verdictStyle("mystery").tone, "muted");
});

test("summary line wording for 0, 1 and all claims", () => {
  assert.equal(summaryLine([], 0), "No claims to verify.");
  assert.equal(summaryLine([{ verdict: "supported" }], 0), "1 of 1 claim supported");
  const four = [{ verdict: "supported" }, { verdict: "supported" }, { verdict: "supported" }, { verdict: "rejected" }];
  assert.equal(summaryLine(four, 1), "3 of 4 claims supported · 1 citation rejected");
  assert.equal(summaryLine(four, 2), "3 of 4 claims supported · 2 citations rejected");
  assert.equal(summaryLine([{ verdict: "supported" }, { verdict: "supported" }], 0), "2 of 2 claims supported");
});

test("rank-to-bar-width mapping", () => {
  assert.equal(rankBarWidth(null), 0);
  assert.equal(rankBarWidth(1), 100);
  assert.equal(rankBarWidth(26), 50);
  assert.equal(rankBarWidth(500), 6);
  assert.equal(rrfBarWidth(2 / 61), 100);
  assert.equal(rrfBarWidth(1 / 61), 50);
  assert.equal(rrfBarWidth(0), 0);
});

test("line geometry runs claim -> span and stops short when rejected", () => {
  const container = { left: 10, top: 20 };
  const claim = { right: 110, top: 100, height: 20 };
  const target = { left: 410, top: 200, height: 40 };
  const ok = lineGeometry(claim, target, container, "supported");
  assert.deepEqual([ok.x1, ok.y1, ok.x2, ok.y2, ok.stopShort], [100, 90, 400, 200, false]);
  const bad = lineGeometry(claim, target, container, "rejected");
  assert.equal(bad.stopShort, true);
  assert.equal(bad.x2, 100 + 300 * 0.6);
});

test("pct", () => {
  assert.equal(pct(0.834), "83%");
  assert.equal(pct(null), "—");
});

test("API response parsing and error classes", () => {
  assert.equal(classifyStatus(503), "unavailable");
  assert.equal(classifyStatus(422), "invalid");
  assert.equal(classifyStatus(404), "notfound");
  assert.equal(classifyStatus(0), "network");
  assert.equal(classifyStatus(500), "server");
  assert.match(errorMessage(new ApiError("unavailable", 503, "x")), /Model unreachable\. Retrieval still works\./);
  assert.match(errorMessage(new ApiError("network", 0, "x")), /Can't reach the API/);
  assert.equal(errorMessage(new ApiError("invalid", 422, "File is too large.")), "File is too large.");
  assert.throws(() => parseAskResponse({}), /Malformed/);
  assert.throws(() => parseAskResponse(null), /Malformed/);
  const parsed = parseAskResponse({
    answer_sentences: [{ text: "t", citations: [], verdict: "supported" }], sources: [], rejected_citation_count: 0,
  });
  assert.deepEqual(parsed.answer_sentences[0].matched, []);
  assert.equal(parsed.degraded, null);
  assert.equal(partialResult("q", []).answer_sentences.length, 0);
});
