import type { NextConfig } from "next";

/**
 * Static export: `npm run build` emits a fully static site in `out/`
 * that any file server can host. Data is read from `public/data/*.json`
 * at build time (server components) or fetched at runtime (client).
 */
const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: { unoptimized: true },
  // This server has a low inotify limit (fs.inotify.max_user_watches=8192),
  // which makes `next dev` crash with "OS file watch limit reached".
  // `npm run dev` sets NEXT_DEV_POLL=1 (Turbopack) and WATCHPACK_POLLING=true
  // (Next server watchers) to fall back to polling.
  ...(process.env.NEXT_DEV_POLL ? { watchOptions: { pollIntervalMs: 1000 } } : {}),
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
