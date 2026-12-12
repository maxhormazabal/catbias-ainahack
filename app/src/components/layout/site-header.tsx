"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ChevronDown, Scale } from "lucide-react";
import { DropdownMenu } from "radix-ui";

import { ThemeToggle } from "@/components/layout/theme-toggle";
import { site } from "@/content/story";
import { cn } from "@/lib/utils";

const itemClass = (active: boolean) =>
  cn(
    "rounded-md px-1.5 py-1.5 text-[0.8rem] whitespace-nowrap transition-colors sm:px-3 sm:text-sm",
    active
      ? "bg-secondary text-foreground font-medium"
      : "text-muted-foreground hover:text-foreground hover:bg-secondary/60",
  );

export function SiteHeader() {
  const pathname = usePathname();
  const { nav } = site;
  const inFindings = pathname.startsWith("/findings");
  return (
    <header lang="ca" className="bg-background sticky top-0 z-40 border-b">
      <div className="mx-auto flex h-14 max-w-[1720px] items-center gap-2 px-3 sm:gap-6 sm:px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <span className="bg-primary text-primary-foreground grid size-7 place-items-center rounded-md">
            <Scale className="size-4" />
          </span>
          <span className="hidden md:inline">{site.name}</span>
        </Link>
        <nav className="flex items-center gap-0.5 text-sm sm:gap-1">
          <Link href="/" className={itemClass(pathname === "/")}>
            {nav.story}
          </Link>
          <Link href="/findings/" className={itemClass(inFindings)}>
            {nav.findings}
          </Link>
          <DropdownMenu.Root modal={false}>
            <DropdownMenu.Trigger
              className={cn(
                itemClass(pathname !== "/" && !inFindings),
                "inline-flex items-center gap-1",
              )}
            >
              {nav.explore}
              <ChevronDown className="size-4" aria-hidden />
            </DropdownMenu.Trigger>
            <DropdownMenu.Portal>
              <DropdownMenu.Content
                lang="ca"
                align="start"
                sideOffset={6}
                className="bg-popover text-popover-foreground z-50 min-w-56 rounded-lg border p-1 text-sm shadow-lg"
              >
                {nav.items.map((item) => (
                  <DropdownMenu.Item key={item.href} asChild>
                    <Link
                      href={item.href}
                      className="data-[highlighted]:bg-secondary block rounded-md px-3 py-2 outline-none"
                    >
                      {item.label}
                    </Link>
                  </DropdownMenu.Item>
                ))}
              </DropdownMenu.Content>
            </DropdownMenu.Portal>
          </DropdownMenu.Root>
        </nav>
        <div className="ml-auto">
          <ThemeToggle label={site.theme} />
        </div>
      </div>
    </header>
  );
}
