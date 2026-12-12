"use client";

import { useRouter } from "next/navigation";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { BundleEntry } from "@/lib/data-types";

/** Switch between result bundles (navigates to `/results/<bundle>/`). */
export function BundlePicker({
  bundles,
  current,
  defaultId,
  basePath = "/results",
}: {
  bundles: BundleEntry[];
  current: string;
  defaultId?: string;
  /** Route prefix the picker navigates to (pipeline 1: `/results`, pipeline 2: `/marked/results`). */
  basePath?: string;
}) {
  const router = useRouter();
  return (
    <Select value={current} onValueChange={(v) => router.push(`${basePath}/${v}/`)}>
      <SelectTrigger className="w-64" aria-label="Result bundle">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {bundles.map((b) => (
          <SelectItem key={b.bundle_id} value={b.bundle_id}>
            {b.label} ({b.kind}){b.bundle_id === defaultId ? " · default" : ""}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
