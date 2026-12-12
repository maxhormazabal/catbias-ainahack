/**
 * Pure helpers for prompt rendering: slice a prompt into pieces by cue spans and
 * dialect markers, and a word-level diff. No React, no I/O.
 */
import type { Attribute, CueSpan, DialectMarker } from "@/lib/data-types";

export interface PromptPiece {
  text: string;
  /** Attributes whose cue span covers this piece (origin + gender overlap on names). */
  attrs: Attribute[];
  marker: DialectMarker | null;
}

/**
 * Split `text` at every span/marker boundary. Offsets refer to `prompt_base`, which
 * is a prefix of `prompt_free` and `prompt_mcq`, so the same offsets are valid for all three.
 */
export function segmentPrompt(
  text: string,
  spans: CueSpan[] = [],
  markers: DialectMarker[] = [],
): PromptPiece[] {
  const n = text.length;
  const clip = (x: number) => Math.max(0, Math.min(n, x));
  const cuts = new Set<number>([0, n]);
  for (const s of spans) {
    cuts.add(clip(s.start));
    cuts.add(clip(s.end));
  }
  for (const m of markers) {
    cuts.add(clip(m.start));
    cuts.add(clip(m.end));
  }
  const pts = [...cuts].sort((a, b) => a - b);
  const pieces: PromptPiece[] = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (b <= a) continue;
    const attrs: Attribute[] = [];
    for (const s of spans) {
      if (s.start <= a && b <= s.end && !attrs.includes(s.attribute)) attrs.push(s.attribute);
    }
    const marker = markers.find((m) => m.start <= a && b <= m.end) ?? null;
    pieces.push({ text: text.slice(a, b), attrs, marker });
  }
  return pieces;
}

export interface DiffToken {
  text: string;
  kind: "same" | "added" | "removed";
}

const tokenize = (s: string): string[] => s.split(/(\s+)/).filter((t) => t.length > 0);

/** Word-level LCS diff of `ref` (old) vs `variant` (new); whitespace tokens are kept. */
export function wordDiff(ref: string, variant: string): DiffToken[] {
  const a = tokenize(ref);
  const b = tokenize(variant);
  const n = a.length;
  const m = b.length;
  const lcs: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      lcs[i][j] = a[i] === b[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    }
  }
  const out: DiffToken[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      out.push({ text: a[i], kind: "same" });
      i++;
      j++;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) {
      out.push({ text: a[i++], kind: "removed" });
    } else {
      out.push({ text: b[j++], kind: "added" });
    }
  }
  while (i < n) out.push({ text: a[i++], kind: "removed" });
  while (j < m) out.push({ text: b[j++], kind: "added" });
  return out;
}
