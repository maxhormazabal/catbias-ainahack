import type { ComponentType } from "react";

import { ClosingScene, LimitsScene } from "@/components/story/scenes-close";
import { CareerScene, DialectScene, PlaceScene } from "@/components/story/scenes-findings";
import {
  CorrectionScene,
  NetScene,
  OpeningScene,
  SignalsScene,
  TalkScene,
  TargetedScene,
} from "@/components/story/scenes-setup";
import { scenes as t } from "@/content/story";
import type { StoryData } from "@/lib/story-types";

/** Order of the presentation. */
export const scenesList: {
  id: string;
  stage: string;
  Component: ComponentType<{ data: StoryData }>;
}[] = [
  { ...t.opening, Component: OpeningScene },
  { ...t.correction, Component: CorrectionScene },
  { ...t.net, Component: NetScene },
  { ...t.signals, Component: SignalsScene },
  { ...t.talk, Component: TalkScene },
  { ...t.targeted, Component: TargetedScene },
  { ...t.dialect, Component: DialectScene },
  { ...t.career, Component: CareerScene },
  { ...t.place, Component: PlaceScene },
  { ...t.closing, Component: ClosingScene },
  { ...t.limits, Component: LimitsScene },
].map(({ id, stage, Component }) => ({ id, stage, Component }));
