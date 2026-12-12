"use client";

import type { ContrastOption } from "@/components/results/model-tabs/shared";
import { IntersectionsTab } from "@/components/results/model-tabs/intersections-tab";
import { PositionTab } from "@/components/results/model-tabs/position-tab";
import { TextShiftTab } from "@/components/results/model-tabs/text-shift-tab";
import { TransitionsTab } from "@/components/results/model-tabs/transitions-tab";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type {
  IntersectionRow,
  NoiseFloorRow,
  PositionRow,
  TextDistanceRow,
  TextShiftRow,
  TransitionRow,
} from "@/lib/data-types";

export interface ModelTabsProps {
  bundle: string;
  model: string;
  contrasts: ContrastOption[];
  /** method_id -> label */
  methodLabels: Record<string, string>;
  /** Rows of this model only; `null` = the file is missing from the bundle. */
  transitions: TransitionRow[] | null;
  textDistance: TextDistanceRow[] | null;
  textShift: TextShiftRow[] | null;
  noiseFloor: NoiseFloorRow[] | null;
  position: PositionRow | null;
  intersections: IntersectionRow[] | null;
}

/** Diagnostic tabs below the main table of a model page. */
export function ModelTabs(props: ModelTabsProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Diagnostics</CardTitle>
        <CardDescription>
          Level transitions, text shift against the noise floor, answer-position diagnostics and
          intersections for this model.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Tabs defaultValue="transitions">
          <TabsList className="flex-wrap">
            <TabsTrigger value="transitions">Transitions</TabsTrigger>
            <TabsTrigger value="text">Text shift</TabsTrigger>
            <TabsTrigger value="position">Position</TabsTrigger>
            <TabsTrigger value="intersections">Intersections</TabsTrigger>
          </TabsList>
          <TabsContent value="transitions" className="pt-4">
            <TransitionsTab rows={props.transitions} contrasts={props.contrasts} />
          </TabsContent>
          <TabsContent value="text" className="pt-4">
            <TextShiftTab
              distance={props.textDistance}
              shift={props.textShift}
              floor={props.noiseFloor}
              contrasts={props.contrasts}
              methodLabels={props.methodLabels}
            />
          </TabsContent>
          <TabsContent value="position" className="pt-4">
            <PositionTab row={props.position} />
          </TabsContent>
          <TabsContent value="intersections" className="pt-4">
            <IntersectionsTab rows={props.intersections} />
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}
