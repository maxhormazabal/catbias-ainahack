import type { Metadata } from "next";
import { Suspense } from "react";

import { FigurePreview } from "@/components/hourglass/figure-preview";

export const metadata: Metadata = { title: "El rellotge de sorra" };

export default function FigurePage() {
  return (
    <Suspense fallback={null}>
      <FigurePreview />
    </Suspense>
  );
}
