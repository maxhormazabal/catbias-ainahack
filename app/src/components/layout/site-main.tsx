"use client";

import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { site } from "@/content/story";

/** Page width and footer. The story (`/`) uses the whole window and closes itself, so it gets neither. */
export function SiteMain({ children }: { children: ReactNode }) {
  if (usePathname() === "/") return <main className="flex-1">{children}</main>;
  return (
    <>
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-10 sm:px-6">{children}</main>
      <footer lang="ca" className="text-muted-foreground border-t py-6 text-center text-xs">
        {site.footer}
      </footer>
    </>
  );
}
