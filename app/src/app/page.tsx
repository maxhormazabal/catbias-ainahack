import type { Metadata } from "next";

import { Story } from "@/components/story/story";
import { scenes } from "@/content/story";
import { loadData } from "@/lib/data";
import type { DataFile } from "@/lib/data-types";
import type { StoryData } from "@/lib/story-types";

export const metadata: Metadata = { description: scenes.opening.title };

export default async function HomePage() {
  const { data } = await loadData<DataFile<StoryData>>("story/story.json");
  return <Story data={data} />;
}
