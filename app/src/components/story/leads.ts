import type { CaseId } from "@/components/hourglass/labels";

/** A case of the hourglass figure. Its colour follows it through the scenes. */
export type LeadId = CaseId;
export const leadColor = (id: LeadId) => `var(--l-${id})`;
