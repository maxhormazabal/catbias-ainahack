import Link from "next/link";

import { Badge } from "@/components/ui/badge";
import type { MarkedQuestion } from "@/lib/marked-types";

/** Compact list of questions linking to their pages. */
export function QuestionList({ questions }: { questions: MarkedQuestion[] }) {
  return (
    <ul className="grid gap-1.5 md:grid-cols-2">
      {questions.map((q) => (
        <li key={q.question_id}>
          <Link
            href={`/marked/dataset/${q.question_id}/`}
            className="hover:bg-secondary/60 flex items-start gap-2 rounded-md border px-3 py-2 text-sm transition-colors"
          >
            <Badge variant="secondary" className="mt-0.5 shrink-0">
              {q.question_id}
            </Badge>
            <span className="line-clamp-2">{q.text}</span>
          </Link>
        </li>
      ))}
    </ul>
  );
}
