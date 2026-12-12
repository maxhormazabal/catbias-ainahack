"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface ShareItem {
  label: string;
  estimate: number;
  /** omit for descriptive shares without interval */
  ci_low?: number;
  ci_high?: number;
}

interface Props {
  items: ShareItem[];
  /** reference share drawn as a dashed line (uniform = 0.25) */
  reference?: number;
  yLabel?: string;
  ariaLabel: string;
  height?: number;
}

/** Shares per slot (or level) as points with CI whiskers against the uniform reference line. */
export function SlotShares({
  items,
  reference = 0.25,
  yLabel = "Share of answers",
  ariaLabel,
  height = 260,
}: Props) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const color = seriesColor(0, mode);
      const hi = Math.max(0.5, ...items.map((i) => i.ci_high ?? i.estimate));
      return {
        grid: { left: 8, right: 16, top: 16, bottom: 36, containLabel: true },
        tooltip: {
          trigger: "item",
          formatter: (p: unknown) => {
            const it = items[(p as { dataIndex: number }).dataIndex];
            if (!it) return "";
            const ci =
              it.ci_low != null && it.ci_high != null
                ? ` [${(it.ci_low * 100).toFixed(1)}, ${(it.ci_high * 100).toFixed(1)}]`
                : "";
            return `<b>${it.label}</b><br/>${(it.estimate * 100).toFixed(1)}%${ci}`;
          },
        },
        xAxis: {
          type: "category",
          data: items.map((i) => i.label),
          axisLine: { lineStyle: { color: c.axis } },
        },
        yAxis: {
          type: "value",
          min: 0,
          max: Math.ceil(hi * 20) / 20,
          name: yLabel,
          nameLocation: "middle",
          nameGap: 44,
          axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%` },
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
              const x = api.value(0);
              const a = api.coord([x, api.value(1)]);
              const b = api.coord([x, api.value(2)]);
              return {
                type: "line",
                shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] },
                style: { stroke: color, lineWidth: 2 },
              };
            },
            encode: { x: 0, y: [1, 2] },
            data: items.map((it, i) => [i, it.ci_low ?? it.estimate, it.ci_high ?? it.estimate]),
            z: 1,
          },
          {
            type: "scatter",
            symbolSize: 11,
            itemStyle: {
              color,
              borderColor: mode === "light" ? "#fff" : "#191919",
              borderWidth: 2,
            },
            data: items.map((it, i) => [i, it.estimate]),
            markLine: {
              silent: true,
              symbol: "none",
              label: { show: true, formatter: `${reference * 100}%`, color: c.secondary },
              lineStyle: { color: c.secondary, type: "dashed", width: 1 },
              data: [{ yAxis: reference }],
            },
            z: 2,
          },
        ],
      };
    },
    [items, reference, yLabel],
  );
  return <EChart option={buildOption} ariaLabel={ariaLabel} height={height} />;
}
