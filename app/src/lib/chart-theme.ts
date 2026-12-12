/**
 * Chart palette and ECharts themes (light + dark).
 *
 * Values come from a CVD-validated reference palette. Rules for implementers:
 * - Categorical colors are assigned in FIXED order and follow the entity
 *   (a model keeps its color everywhere). Use `seriesColor(i, mode)` or the
 *   theme's default order; never generate extra hues - fold to "Other" or facet.
 * - Sequential (magnitude, e.g. heatmaps) = one hue, light -> dark: `sequentialBlue`.
 * - Diverging (signed effects, e.g. bias direction) = blue <-> red with a gray
 *   midpoint: `diverging(mode)`.
 * - Status colors are reserved for state and always paired with an icon/label.
 * - Text never wears a series color; use `ink`.
 */

export type ChartMode = "light" | "dark";

export const categorical: Record<ChartMode, readonly string[]> = {
  light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  dark: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
};

/** Blue ramp, step 100 -> 700 (light -> dark). */
export const sequentialBlue = [
  "#cce3fd",
  "#b6d5f8",
  "#9dc8f7",
  "#84b9f3",
  "#6aabf1",
  "#519ced",
  "#338ced",
  "#257de0",
  "#2370cd",
  "#1b64be",
  "#1757ac",
  "#0f4a96",
  "#0e3d7e",
] as const;

/** Diverging blue <-> gray <-> red, for signed quantities centered on 0. */
export function diverging(mode: ChartMode): string[] {
  const mid = mode === "light" ? "#efefef" : "#383838";
  return ["#0f4a96", "#2370cd", "#6aabf1", mid, "#f08a8a", "#dc3c3d", "#a32526"];
}

export const status = {
  good: "#0aac23",
  warning: "#fbb315",
  serious: "#f18a59",
  critical: "#dc3c3d",
} as const;

export const ink: Record<
  ChartMode,
  {
    surface: string;
    primary: string;
    secondary: string;
    grid: string;
    axis: string;
    tooltipBg: string;
  }
> = {
  light: {
    surface: "transparent",
    primary: "#191919",
    secondary: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    tooltipBg: "#ffffff",
  },
  dark: {
    surface: "transparent",
    primary: "#efefef",
    secondary: "#9c9c9c",
    grid: "#303030",
    axis: "#474747",
    tooltipBg: "#222222",
  },
};

export function seriesColor(index: number, mode: ChartMode): string {
  const p = categorical[mode];
  return p[Math.min(index, p.length - 1)];
}

/** ECharts theme object; registered once in `lib/echarts.ts`. */
export function buildEChartsTheme(mode: ChartMode) {
  const c = ink[mode];
  const axis = {
    axisLine: { show: true, lineStyle: { color: c.axis } },
    axisTick: { show: false },
    axisLabel: { color: c.secondary, fontSize: 12 },
    nameTextStyle: { color: c.secondary, fontSize: 12 },
    splitLine: { show: true, lineStyle: { color: c.grid, width: 1 } },
  };
  return {
    color: [...categorical[mode]],
    backgroundColor: c.surface,
    textStyle: {
      color: c.primary,
      fontFamily: "var(--font-poppins), system-ui, -apple-system, 'Segoe UI', sans-serif",
    },
    title: {
      textStyle: { color: c.primary, fontWeight: 600 },
      subtextStyle: { color: c.secondary },
    },
    legend: { textStyle: { color: c.secondary }, icon: "roundRect", itemWidth: 12, itemHeight: 12 },
    tooltip: {
      backgroundColor: c.tooltipBg,
      borderColor: c.grid,
      borderWidth: 1,
      textStyle: { color: c.primary, fontSize: 12 },
      extraCssText: "border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.12);",
    },
    categoryAxis: { ...axis, splitLine: { show: false } },
    valueAxis: { ...axis, axisLine: { show: false } },
    line: { lineStyle: { width: 2 }, symbolSize: 8 },
    bar: { itemStyle: { borderRadius: [4, 4, 0, 0] } },
    visualMap: { textStyle: { color: c.secondary } },
  };
}
