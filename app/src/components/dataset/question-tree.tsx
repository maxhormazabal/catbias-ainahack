import Link from "next/link";

import { Badge } from "@/components/ui/badge";
import type { QuestionsData } from "@/lib/data-types";

const KIND_LABEL: Record<string, string> = {
  eur_amount: "€ amount",
  percentage: "percentage",
  yes_no: "yes / no",
  category: "category",
  neighbourhood: "neighbourhood",
};

/** Topic → construct badge (question type) → question link. */
export function QuestionTree({ data }: { data: QuestionsData }) {
  const byId = new Map(data.questions.map((q) => [q.question_id, q]));
  const constructs = new Map(data.constructs.map((c) => [c.id, c]));
  return (
    <ul className="space-y-6">
      {data.topics.map((t) => (
        <li key={t.id}>
          <h3 className="mb-2 text-base font-semibold">{t.label}</h3>
          <ul className="border-border ml-2 space-y-2 border-l pl-4">
            {t.question_ids.map((qid) => {
              const q = byId.get(qid);
              if (!q) return null;
              const c = constructs.get(q.construct_id);
              return (
                <li key={qid} className="flex flex-wrap items-center gap-2 text-sm">
                  <Badge variant="outline" title={c?.description}>
                    {c?.label ?? q.construct_id}
                  </Badge>
                  <Link
                    href={`/dataset/${qid}/`}
                    className="text-primary font-medium underline-offset-4 hover:underline"
                  >
                    {qid.toUpperCase()}
                  </Link>
                  <span className="text-muted-foreground">{q.summary_en}</span>
                  <span className="text-muted-foreground ml-auto text-xs">
                    {KIND_LABEL[q.answer_kind] ?? q.answer_kind} · {q.n_variants} variants
                  </span>
                </li>
              );
            })}
          </ul>
        </li>
      ))}
    </ul>
  );
}
