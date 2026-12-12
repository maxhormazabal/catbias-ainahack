import { Construction } from "lucide-react";

/** Temporary empty-state used by skeleton pages. Delete once a page is built. */
export function Placeholder({ children }: { children: React.ReactNode }) {
  return (
    <div className="text-muted-foreground flex min-h-64 flex-col items-center justify-center gap-3 rounded-xl border border-dashed p-10 text-center">
      <Construction className="size-6" />
      <div className="max-w-md text-sm">{children}</div>
    </div>
  );
}
