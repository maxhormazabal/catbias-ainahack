/**
 * Tree-shaken ECharts setup. Register every chart type / component the app
 * uses HERE (and only here), so bundle size stays small. If a chart renders
 * blank with a console warning like "Component X not exists", add it below.
 */
import * as echarts from "echarts/core";
import {
  BarChart,
  BoxplotChart,
  CustomChart,
  HeatmapChart,
  LineChart,
  SankeyChart,
  ScatterChart,
} from "echarts/charts";
import {
  AriaComponent,
  DataZoomComponent,
  DatasetComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TitleComponent,
  TooltipComponent,
  TransformComponent,
  VisualMapComponent,
} from "echarts/components";
import { LabelLayout, UniversalTransition } from "echarts/features";
import { SVGRenderer } from "echarts/renderers";

import { buildEChartsTheme } from "@/lib/chart-theme";

echarts.use([
  BarChart,
  BoxplotChart,
  CustomChart,
  HeatmapChart,
  LineChart,
  SankeyChart,
  ScatterChart,
  AriaComponent,
  DataZoomComponent,
  DatasetComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TitleComponent,
  TooltipComponent,
  TransformComponent,
  VisualMapComponent,
  LabelLayout,
  UniversalTransition,
  SVGRenderer,
]);

echarts.registerTheme("app-light", buildEChartsTheme("light"));
echarts.registerTheme("app-dark", buildEChartsTheme("dark"));

export { echarts };
export type { EChartsCoreOption as EChartsOption } from "echarts/core";
