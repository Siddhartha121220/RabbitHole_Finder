import type { TrailOut } from "@/lib/api";
import { cleanTitle } from "@/lib/format";

/** The same trail as text: every step with its full caption and link. */
export function TrailView({ trail, writing }: { trail: TrailOut; writing?: boolean }) {
  return (
    <section aria-labelledby="trail-title">
      <h2 id="trail-title" className="font-display text-2xl">
        The whole trail
      </h2>
      {trail.intro && <p className="mt-1 text-ink-soft">{trail.intro}</p>}
      <ol className="mt-[21px] border-t border-line">
        {trail.steps.map((s, i) => (
          <li
            key={s.id}
            className="grid grid-cols-[34px_1fr] border-b border-line py-[21px]"
            data-testid="trail-step"
          >
            <span className="pt-1 text-sm tabular-nums text-ink-soft">
              {i + 1}
            </span>
            <div>
            <a href={s.url} target="_blank" rel="noreferrer" className="font-display text-xl hover:text-accent hover:underline">
              {cleanTitle(s.title)}
            </a>
            <p className="mt-1 max-w-[65ch] text-ink-soft">{s.why}</p>
            </div>
          </li>
        ))}
      </ol>
      <p className="mt-[13px] text-sm text-ink-soft">
        {trail.model === "template"
          ? `Captions are quoted from the articles themselves.${writing ? " Written ones are on their way." : ""}`
          : `Explanations written by ${trail.model} from passages of these articles; every link is checked against our article table.`}
      </p>
    </section>
  );
}
