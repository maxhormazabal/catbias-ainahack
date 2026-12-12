"use client";

import { useEffect } from "react";

/** The root layout is shared and says `lang="en"`; pages written in another language set it while they are open. */
export function DocumentLang({ lang }: { lang: string }) {
  useEffect(() => {
    const before = document.documentElement.lang;
    document.documentElement.lang = lang;
    return () => {
      document.documentElement.lang = before;
    };
  }, [lang]);
  return null;
}
