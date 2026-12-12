"use client";

import { useEffect, useRef } from "react";
import { useTheme } from "next-themes";

import { echarts, type EChartsOption } from "@/lib/echarts";
import type { ChartMode } from "@/lib/chart-theme";
import { cn } from "@/lib/utils";

type ECharts = ReturnType<typeof echarts.init>;

export interface EChartProps {
  /** Full ECharts option. Build it with `useMemo` (or a pure function of the mode). */
  option: EChartsOption | ((mode: ChartMode) => EChartsOption);
  /** CSS height of the chart; width always fills the container. */
  height?: number | string;
  className?: string;
  /** Accessible description of what the chart shows. */
  ariaLabel: string;
  /** Optional event handlers, e.g. `{ click: (p) => ... }`. */
  onEvents?: Record<string, (params: unknown) => void>;
}

/**
 * Base chart wrapper. Every chart in the app should render through this:
 * it handles init/dispose, light/dark themes, resizing and SSR safety.
 * Domain charts (forest plot, heatmap, sankey...) live next to this file and
 * only build an `option` from typed props.
 */
export function EChart({ option, height = 360, className, ariaLabel, onEvents }: EChartProps) {
  const ref = useRef<HTMLDivElement>(null);
  const chartRef = useRef<ECharts | null>(null);
  const { resolvedTheme } = useTheme();
  const mode: ChartMode = resolvedTheme === "dark" ? "dark" : "light";

  // (Re)create the instance when the theme changes.
  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current, `app-${mode}`, { renderer: "svg" });
    chartRef.current = chart;
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, [mode]);

  // Apply option on every change.
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const resolved = typeof option === "function" ? option(mode) : option;
    chart.setOption({ aria: { enabled: true }, ...resolved }, { notMerge: true });
  }, [option, mode]);

  // Bind events.
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !onEvents) return;
    for (const [name, fn] of Object.entries(onEvents)) chart.on(name, fn);
    return () => {
      for (const [name, fn] of Object.entries(onEvents)) chart.off(name, fn);
    };
  }, [onEvents, mode]);

  return (
    <div
      ref={ref}
      role="img"
      aria-label={ariaLabel}
      className={cn("w-full", className)}
      style={{ height }}
    />
  );
}
