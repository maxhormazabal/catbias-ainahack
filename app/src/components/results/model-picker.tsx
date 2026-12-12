"use client";

import { useRouter } from "next/navigation";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

/** Switch model within a bundle (navigates to `/results/<bundle>/<model>/`). */
export function ModelPicker({
  bundle,
  models,
  current,
}: {
  bundle: string;
  models: { tag: string; label: string }[];
  current?: string;
}) {
  const router = useRouter();
  return (
    <Select value={current} onValueChange={(v) => router.push(`/results/${bundle}/${v}/`)}>
      <SelectTrigger className="w-56" aria-label="Model">
        <SelectValue placeholder="Choose a model" />
      </SelectTrigger>
      <SelectContent>
        {models.map((m) => (
          <SelectItem key={m.tag} value={m.tag}>
            {m.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
