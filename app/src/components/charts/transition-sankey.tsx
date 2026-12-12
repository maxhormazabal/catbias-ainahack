"use client";

import { useCallback } from "react";

import { EChart } from "@/components/charts/echart";
import { categorical, ink, type ChartMode } from "@/lib/chart-theme";
import type { EChartsOption } from "@/lib/echarts";

interface TransitionSankeyProps {
  /** 4x4 counts, rows = reference level, cols = variant level */
  matrix: number[][];
  ariaLabel: string;
  height?: number;
}

/** Sankey of reference level -> variant level flows (zero flows are dropped). */
export function TransitionSankey({ matrix, ariaLabel, height = 320 }: TransitionSankeyProps) {
  const buildOption = useCallback(
    (mode: ChartMode): EChartsOption => {
      const c = ink[mode];
      const n = matrix.length;
      const colors = categorical[mode];
      const nodes = [
        ...matrix.map((_, i) => ({
          name: `Ref ${i + 1}`,
          itemStyle: { color: colors[i % colors.length] },
        })),
        ...matrix.map((_, i) => ({
          name: `Var ${i + 1}`,
          itemStyle: { color: colors[i % colors.length] },
        })),
      ];
      const links = matrix.flatMap((row, r) =>
        row
          .map((v, k) => ({ source: `Ref ${r + 1}`, target: `Var ${k + 1}`, value: v }))
          .filter((l) => l.value > 0),
      );
      return {
        tooltip: { trigger: "item" },
        series: [
          {
            type: "sankey",
            left: 8,
            right: 56,
            top: 8,
            bottom: 8,
            nodeWidth: 14,
            nodeGap: 10,
            data: nodes.slice(0, 2 * n),
            links,
            label: { color: c.primary },
            lineStyle: { color: "gradient", opacity: 0.35 },
            emphasis: { focus: "adjacency" },
          },
        ],
      };
    },
    [matrix],
  );
  return <EChart option={buildOption} ariaLabel={ariaLabel} height={height} />;
}
