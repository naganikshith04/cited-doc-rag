// Smoke check after `next build`: the prerendered page must contain the empty-state copy.
import { readFileSync, existsSync } from "node:fs";

const file = ".next/server/app/index.html";
if (!existsSync(file)) {
  console.error(`${file} not found. Run "npm run build" first.`);
  process.exit(1);
}
const html = readFileSync(file, "utf8");
for (const copy of ["Load a document.", "Everything stays on this machine."]) {
  if (!html.includes(copy)) {
    console.error(`Missing empty-state copy: ${copy}`);
    process.exit(1);
  }
}
console.log("Empty-state copy present in the built page.");
