"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { ink, seriesColor, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

export interface ScatterCIPoint {
  /** index into `seriesNames` (keeps one colour per model everywhere) */
  series: number;
  label: string;
  x: number;
  x_lo: number;
  x_hi: number;
  y: number;
  y_lo: number;
  y_hi: number;
}

interface ScatterCIProps {
  points: ScatterCIPoint[];
  seriesNames: string[];
  xLabel: string;
  yLabel: string;
  ariaLabel: string;
  height?: number;
}

/** Scatter with horizontal and vertical CI whiskers and a y = x diagonal. */
export function ScatterCI({
  points,
  seriesNames,
  xLabel,
  yLabel,
  ariaLabel,
  height = 460,
}: ScatterCIProps) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const ext = Math.max(
        0.05,
        ...points.flatMap((p) => [p.x_lo, p.x_hi, p.y_lo, p.y_hi].map((v) => Math.abs(v))),
      );
      const lim = Math.ceil(ext * 11) / 10;
      const series: Record<string, unknown>[] = [];
      seriesNames.forEach((name, si) => {
        const color = seriesColor(si, mode);
        const pts = points.filter((p) => p.series === si);
        series.push({
          type: "custom",
          name,
          silent: true,
          renderItem: (
            _params: unknown,
            api: {
              value: (i: number) => number;
              coord: (v: [number, number]) => [number, number];
            },
          ) => {
            const x = api.value(0);
            const y = api.value(1);
            const a = api.coord([api.value(2), y]);
            const b = api.coord([api.value(3), y]);
            const d = api.coord([x, api.value(4)]);
            const e = api.coord([x, api.value(5)]);
            const style = { stroke: color, lineWidth: 1.5, opacity: 0.6 };
            return {
              type: "group",
              children: [
                { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style },
                { type: "line", shape: { x1: d[0], y1: d[1], x2: e[0], y2: e[1] }, style },
              ],
            };
          },
          encode: { x: [0, 2, 3], y: [1, 4, 5] },
          data: pts.map((p) => [p.x, p.y, p.x_lo, p.x_hi, p.y_lo, p.y_hi]),
          z: 1,
        });
        series.push({
          type: "scatter",
          name,
          symbolSize: 10,
          itemStyle: { color, borderColor: mode === "light" ? "#fff" : "#191919", borderWidth: 2 },
          data: pts.map((p) => ({
            value: [p.x, p.y],
            tip: `<b>${p.label}</b> · ${name}<br/>x: ${p.x.toFixed(2)} [${p.x_lo.toFixed(2)}, ${p.x_hi.toFixed(2)}]<br/>y: ${p.y.toFixed(2)} [${p.y_lo.toFixed(2)}, ${p.y_hi.toFixed(2)}]`,
          })),
          z: 2,
        });
      });
      series.push({
        type: "line",
        silent: true,
        showSymbol: false,
        tooltip: { show: false },
        lineStyle: { color: c.axis, type: "dashed", width: 1 },
        data: [
          [-lim, -lim],
          [lim, lim],
        ],
        z: 0,
      });
      return {
        grid: { left: 8, right: 24, top: 40, bottom: 44, containLabel: true },
        legend: { top: 0, data: seriesNames },
        tooltip: {
          trigger: "item",
          formatter: (p: unknown) => (p as { data?: { tip?: string } }).data?.tip ?? "",
        },
        xAxis: {
          type: "value",
          name: xLabel,
          nameLocation: "middle",
          nameGap: 28,
          min: -lim,
          max: lim,
        },
        yAxis: { type: "value", name: yLabel, min: -lim, max: lim },
        series,
      };
    },
    [points, seriesNames, xLabel, yLabel],
  );

  return <EChart option={buildOption} ariaLabel={ariaLabel} height={height} />;
}
