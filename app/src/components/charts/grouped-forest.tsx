"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface GroupedPoint {
  estimate: number;
  ci_low: number;
  ci_high: number;
  significant?: boolean;
  /** Extra tooltip line. */
  note?: string;
}

export interface GroupedSeries {
  name: string;
  /** One entry per category (same order as `categories`); null = missing. */
  points: (GroupedPoint | null)[];
}

interface Props {
  categories: string[];
  series: GroupedSeries[];
  xLabel?: string;
  ariaLabel: string;
  /** Format an estimate for tooltips. */
  fmt?: (x: number) => string;
  height?: number;
}

/**
 * Forest plot with several series per category (dodged vertically): point
 * estimate + CI whisker per series, dashed zero line. Filled marker = significant.
 */
export function GroupedForest({
  categories,
  series,
  xLabel = "Effect",
  ariaLabel,
  fmt = (x) => x.toFixed(3),
  height,
}: Props) {
  const K = series.length;
  const step = Math.min(0.2, 0.8 / Math.max(1, K));
  const yOf = (cat: number, k: number) => cat + (k - (K - 1) / 2) * step;

  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const bg = mode === "light" ? "#fff" : "#191919";
      const tip = (s: GroupedSeries, cat: number) => {
        const p = s.points[cat];
        if (!p) return "";
        return `<b>${categories[cat]}</b><br/>${s.name}: ${fmt(p.estimate)} [${fmt(p.ci_low)}, ${fmt(p.ci_high)}]${p.significant ? " (significant)" : ""}${p.note ? `<br/>${p.note}` : ""}`;
      };
      const out: Record<string, unknown>[] = [];
      series.forEach((s, k) => {
        const color = seriesColor(k, mode);
        const pts = s.points
          .map((p, cat) => (p ? { p, cat } : null))
          .filter((d): d is { p: GroupedPoint; cat: number } => d !== null);
        out.push({
          type: "custom",
          name: s.name,
          silent: true,
          renderItem: (
            _params: unknown,
            api: { value: (i: number) => number; coord: (v: [number, number]) => [number, number] },
          ) => {
            const y = api.value(0);
            const lo = api.coord([api.value(1), y]);
            const hi = api.coord([api.value(2), y]);
            return {
              type: "line",
              shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] },
              style: { stroke: color, lineWidth: 2 },
            };
          },
          encode: { y: 0, x: [1, 2] },
          data: pts.map(({ p, cat }) => [yOf(cat, k), p.ci_low, p.ci_high]),
          z: 1,
        });
        out.push({
          type: "scatter",
          name: s.name,
          symbolSize: 9,
          data: pts.map(({ p, cat }) => ({
            value: [p.estimate, yOf(cat, k)],
            cat,
            itemStyle: p.significant
              ? { color, borderColor: bg, borderWidth: 1.5 }
              : { color: bg, borderColor: color, borderWidth: 2 },
          })),
          tooltip: {
            formatter: (q: unknown) => tip(s, (q as { data: { cat: number } }).data.cat),
          },
          markLine:
            k === 0
              ? {
                  silent: true,
                  symbol: "none",
                  label: { show: false },
                  lineStyle: { color: c.axis, type: "dashed", width: 1 },
                  data: [{ xAxis: 0 }],
                }
              : undefined,
          z: 2,
        });
      });
      return {
        grid: { left: 8, right: 24, top: 36, bottom: 40, containLabel: true },
        legend: { top: 0, data: series.map((s) => s.name) },
        tooltip: { trigger: "item" },
        xAxis: { type: "value", name: xLabel, nameLocation: "middle", nameGap: 28 },
        yAxis: {
          type: "value",
          inverse: true,
          min: -0.5,
          max: categories.length - 0.5,
          interval: 1,
          splitLine: { show: false },
          axisLine: { show: false },
          axisLabel: {
            formatter: (v: number) => (Number.isInteger(v) ? (categories[v] ?? "") : ""),
          },
        },
        series: out,
      } as EChartsOption;
    },
    [categories, series, xLabel, fmt, K, step], // eslint-disable-line react-hooks/exhaustive-deps
  );

  return (
    <EChart
      option={buildOption}
      ariaLabel={ariaLabel}
      height={height ?? 90 + categories.length * (24 + K * 12)}
    />
  );
}
