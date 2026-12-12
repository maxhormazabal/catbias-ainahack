import type { CaseId } from "./labels";

/** Left-to-right order. Chosen so that neighbouring colours stay distinct for colour-blind readers. */
export const CASES: CaseId[] = ["area", "dialect", "office", "career"];
export const caseColor = (id: CaseId) => `var(--l-${id})`;

/** Centre and width, and where its strand leaves the bubble (`from`) and the glass (`exit`), all relative to the lens. */
type Bubble = { x: number; y: number; w: number; from: number; exit: number };

/** Share of the base taken by each case, and the centre of case i (-1..1). */
export const SHARE = 2 / CASES.length;
export const centre = (i: number) => -1 + SHARE * (i + 0.5);

export type Layout = {
  name: "wide" | "tall";
  w: number;
  h: number;
  cx: number;
  docs: { x: number[]; y: number; w: number; h: number; size: number };
  top: { y0: number; y1: number; wide: number; neck: number };
  lens: { y: number; r: number; rim: number; handle: number; angle: number };
  bubble: { h: number; size: number; at: Record<CaseId, Bubble> };
  base: { y0: number; y1: number; wide: number; neck: number; slab: number; curve: number };
  dot: number;
  particles: number;
  outcome: { y: number; size: number; line: number; badge: number; badgeY: number };
};

export const WIDE: Layout = {
  name: "wide",
  w: 1600,
  h: 900,
  cx: 590,
  docs: { x: [405, 775], y: 24, w: 250, h: 92, size: 40 },
  top: { y0: 134, y1: 330, wide: 400, neck: 40 },
  lens: { y: 432, r: 166, rim: 15, handle: 235, angle: 22 },
  bubble: {
    h: 46,
    size: 22,
    at: {
      area: { x: 0, y: -74, w: 128, from: -46, exit: -57 },
      dialect: { x: -76, y: -8, w: 132, from: -24, exit: -19 },
      career: { x: 72, y: -8, w: 134, from: 60, exit: 57 },
      office: { x: 0, y: 58, w: 264, from: 20, exit: 19 },
    },
  },
  base: { y0: 566, y1: 742, wide: 540, neck: 58, slab: 20, curve: 1.3 },
  dot: 4.6,
  particles: 330,
  outcome: { y: 812, size: 31, line: 33, badge: 23, badgeY: 752 },
};

export const TALL: Layout = {
  name: "tall",
  w: 390,
  h: 800,
  cx: 195,
  docs: { x: [113, 277], y: 42, w: 138, h: 50, size: 23 },
  top: { y0: 102, y1: 214, wide: 180, neck: 24 },
  lens: { y: 310, r: 122, rim: 9, handle: 84, angle: 43 },
  bubble: {
    h: 34,
    size: 14.5,
    at: {
      area: { x: 0, y: -50, w: 92, from: -32, exit: -39 },
      dialect: { x: -53, y: -4, w: 90, from: -16, exit: -13 },
      career: { x: 50, y: -4, w: 92, from: 41, exit: 39 },
      office: { x: 0, y: 42, w: 180, from: 14, exit: 13 },
    },
  },
  base: { y0: 412, y1: 566, wide: 188, neck: 38, slab: 12, curve: 1.9 },
  dot: 2.7,
  particles: 190,
  outcome: { y: 734, size: 12.8, line: 16, badge: 12, badgeY: 703 },
};

const r1 = (n: number) => Math.round(n * 10) / 10;

/** Half width of the upper funnel at height y. */
export const topHalf = ({ top: t }: Layout, y: number) => {
  const k = Math.min(1, Math.max(0, (t.y1 - y) / (t.y1 - t.y0)));
  return t.neck + (t.wide - t.neck) * k ** 1.3;
};
/** Half width of the lower funnel at height y. */
export const baseHalf = ({ base: b }: Layout, y: number) => {
  const k = Math.min(1, Math.max(0, (y - b.y0) / (b.y1 - b.y0)));
  return b.neck + (b.wide - b.neck) * k ** b.curve;
};

/** A flow line: the points at a constant share `u` (-1..1) of the funnel's half width. */
export function flow(
  cx: number,
  half: (y: number) => number,
  u: number,
  from: number,
  to: number,
): string {
  const n = 18;
  return Array.from({ length: n + 1 }, (_, i) => {
    const y = from + ((to - from) * i) / n;
    return `${i ? "L" : "M"}${r1(cx + u * half(y))} ${r1(y)}`;
  }).join("");
}

/** Deterministic pseudo-random numbers: the server and the browser must draw the same picture. */
export function random(seed: number) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
}

export type Particle = { x: number; y: number; t: number; shape: number; open: boolean };

/** Many combinations at the mouth of the funnel, hardly any at the neck. Best-candidate sampling keeps them apart. */
export function particles(l: Layout): Particle[] {
  const rnd = random(1692);
  const { y0, y1 } = l.top;
  const end = Math.min(y1, l.lens.y - l.lens.r - l.lens.rim) - l.dot * 2;
  const out: Particle[] = [];
  for (let i = 0; i < l.particles; i++) {
    let best: Particle | null = null;
    let far = -1;
    for (let c = 0; c < 14; c++) {
      const t = rnd() ** 1.25;
      const y = y0 + l.dot * 2 + (end - y0 - l.dot * 2) * t;
      const half = topHalf(l, y) - l.dot * 4;
      const x = l.cx + (rnd() * 2 - 1) * half;
      // Keep clear of the coloured stroke, which runs down the middle.
      if (Math.abs(x - l.cx) < l.dot * 4) continue;
      const d =
        out.reduce((m, p) => Math.min(m, Math.hypot(p.x - x, p.y - y)), 1e9) / (1 + 1.6 * t);
      if (d > far) {
        far = d;
        best = { x: r1(x), y: r1(y), t, shape: i % 4, open: i % 3 === 0 };
      }
    }
    if (best && far > l.dot * 2.6) out.push(best);
  }
  return out;
}

export type FanDot = { x: number; y: number; t: number; r: number };

/** New prompts of one case: few near the neck, a packed row at the base. */
export function fanDots(l: Layout, index: number): FanDot[] {
  const { y0, y1 } = l.base;
  const from = l.lens.y + l.lens.r + l.lens.rim + l.dot * 2.4;
  const rows = 8;
  const out: FanDot[] = [];
  for (let k = 0; k < rows; k++) {
    const t = (k + 0.5) / rows;
    const y = from + (y1 - l.dot * 2.4 - from) * t ** 0.92;
    const half = baseHalf(l, y);
    const band = half * SHARE * 0.86;
    const r = l.dot * (0.62 + 0.42 * t);
    const n = Math.max(1, Math.round(band / (l.dot * (4.6 - 0.9 * t))));
    const mid = l.cx + centre(index) * half;
    for (let j = 0; j < n; j++)
      out.push({
        x: r1(mid + ((j + 0.5) / n - 0.5) * band),
        y: r1(y),
        t: (y - y0) / (y1 - y0),
        r: r1(r),
      });
  }
  return out;
}
