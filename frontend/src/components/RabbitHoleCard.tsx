import Link from "next/link";
import type { Recommendation } from "@/lib/api";
import { cleanTitle, splitLabel } from "@/lib/format";
import { BridgePath } from "./BridgePath";
import { DepthMeter } from "./DepthMeter";
import { FeedbackButtons } from "./FeedbackButtons";

export function RabbitHoleCard(props: {
  hole: Recommendation;
  rank: number;
  href: string;
  seedTitles: string[];
  surprise: number;
}) {
  const { hole, rank } = props;
  const { name, tags } = splitLabel(hole.label);
  return (
    <article
      className="rise grid gap-x-[34px] gap-y-[21px] border-t border-line py-[34px] lg:grid-cols-[8fr_5fr]"
      style={{ animationDelay: `${rank * 70}ms` }}
      data-testid="rabbit-hole"
    >
      <header className="flex gap-[21px]">
        <DepthMeter score={hole.rh_score} />
        <div>
        <h2 className="font-display text-3xl leading-none text-balance sm:text-5xl">
          <Link href={props.href} className="hover:text-accent">
            {name}
          </Link>
        </h2>
        {hole.hook && <p className="mt-[13px] max-w-[60ch] text-lg text-ink-soft">{hole.hook}</p>}
        <p className="mt-[8px] text-sm text-ink-soft">
          {hole.size} articles{tags && `: ${tags}`}
        </p>
          <Link href={props.href} className="mt-[21px] inline-block rounded-full bg-accent px-4 py-2 text-sm font-medium text-card hover:opacity-85">
            Start the trail
          </Link>
        </div>
      </header>
      <div className="space-y-[21px]">
        <div>
          <h3 className="text-sm font-medium">Why this?</h3>
          <p className="mt-1 text-sm">{hole.why}</p>
          <div className="mt-2">
            <BridgePath path={hole.bridge_path} />
          </div>
        </div>
        <div>
          <h3 className="text-sm font-medium">Inside</h3>
          <ul className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-sm">
            {hole.top_articles.map((a) => (
              <li key={a.id}>
                <a href={a.url} target="_blank" rel="noreferrer" className="underline decoration-line underline-offset-4 hover:decoration-accent">
                  {cleanTitle(a.title)}
                </a>
              </li>
            ))}
          </ul>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <FeedbackButtons communityId={hole.id} seedTitles={props.seedTitles} surprise={props.surprise} />
        </div>
      </div>
    </article>
  );
}
