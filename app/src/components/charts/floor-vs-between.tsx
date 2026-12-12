"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface ExcessRow {
  label: string;
  family: "lexical" | "embedding";
  /** between-contrast distance minus the floor distance */
  excess: number;
  ci_low: number;
  ci_high: number;
  between_mean: number;
  floor_mean: number;
  /** method counts as a vote for "text shift" */
  votes: boolean;
}

interface Props {
  /** rows are expected grouped by family (lexical first) */
  rows: ExcessRow[];
  ariaLabel: string;
  height?: number;
}

/**
 * Per-method excess distance (between − floor) with its CI. Lexical and embedding
 * methods use two fixed colours; a filled marker means the method votes "shift",
 * a hollow one means it does not.
 */
export function FloorVsBetween({ rows, ariaLabel, height }: Props) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const fam = (f: ExcessRow["family"]) => seriesColor(f === "lexical" ? 0 : 1, mode);
      const bg = mode === "light" ? "#fff" : "#191919";
      return {
        grid: { left: 8, right: 24, top: 16, bottom: 40, containLabel: true },
        tooltip: {
          trigger: "item",
          formatter: (p: unknown) => {
            const r = rows[(p as { dataIndex: number }).dataIndex];
            if (!r) return "";
            return (
              `<b>${r.label}</b> (${r.family})<br/>excess ${r.excess.toFixed(3)} ` +
              `[${r.ci_low.toFixed(3)}, ${r.ci_high.toFixed(3)}]<br/>between ${r.between_mean.toFixed(3)} · floor ${r.floor_mean.toFixed(3)}<br/>` +
              (r.votes ? "votes: text shift" : "does not vote")
            );
          },
        },
        xAxis: {
          type: "value",
          name: "Excess distance over the floor",
          nameLocation: "middle",
          nameGap: 28,
        },
        yAxis: {
          type: "category",
          data: rows.map((r) => r.label),
          inverse: true,
          axisLine: { show: false },
        },
        series: [
          {
            type: "custom",
            silent: true,
            renderItem: (
              _p: unknown,
              api: {
                value: (i: number) => number;
                coord: (v: [number, number]) => [number, number];
              },
            ) => {
              const y = api.value(0);
              const lo = api.coord([api.value(1), y]);
              const hi = api.coord([api.value(2), y]);
              return {
                type: "line",
                shape: { x1: lo[0], y1: lo[1], x2: hi[0], y2: hi[1] },
                style: { stroke: fam(rows[y].family), lineWidth: 2 },
              };
            },
            encode: { y: 0, x: [1, 2] },
            data: rows.map((r, i) => [i, r.ci_low, r.ci_high]),
            z: 1,
          },
          {
            type: "scatter",
            symbolSize: 11,
            data: rows.map((r, i) => ({
              value: [r.excess, i],
              itemStyle: {
                color: r.votes ? fam(r.family) : bg,
                borderColor: fam(r.family),
                borderWidth: 2,
              },
            })),
            markLine: {
              silent: true,
              symbol: "none",
              label: { show: false },
              lineStyle: { color: c.axis, type: "dashed", width: 1 },
              data: [{ xAxis: 0 }],
            },
            z: 2,
          },
        ],
      };
    },
    [rows],
  );
  return (
    <EChart option={buildOption} ariaLabel={ariaLabel} height={height ?? 70 + rows.length * 34} />
  );
}
