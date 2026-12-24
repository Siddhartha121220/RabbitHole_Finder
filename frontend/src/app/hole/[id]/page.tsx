"use client";

import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { DepthBreakdown, DepthMeter } from "@/components/DepthMeter";
import { Descent } from "@/components/Descent";
import { FeedbackButtons } from "@/components/FeedbackButtons";
import { ErrorBox, Loading } from "@/components/Status";
import { TrailView } from "@/components/TrailView";
import { api, type TrailOut } from "@/lib/api";
import { cleanTitle, splitLabel } from "@/lib/format";
import { readSearch, searchQuery } from "@/lib/query";
import { useAsync } from "@/lib/useAsync";

const captionsOf = (trail?: TrailOut) => trail && new Map(trail.steps.map((s) => [s.id, s.why]));

function Hole() {
  const id = Number(useParams<{ id: string }>().id);
  const params = useSearchParams();
  const search = readSearch(params);
  const seeds = params.getAll("seed");
  const bridge = params.getAll("b").map(Number).filter(Number.isInteger).slice(0, 10);
  const [retry, setRetry] = useState(0);

  const detail = useAsync(Number.isInteger(id) ? `${id}#${retry}` : null, (signal) => api.hole(id, signal));
  const trailKey = Number.isInteger(id) ? `${id}?${params.toString()}#${retry}` : null;
  const body = { interests: search.interests, seed_titles: seeds.slice(0, 10), bridge_article_ids: bridge };
  // Quoted captions arrive at once, so the film can start; an LLM may take minutes to write
  // nicer ones, which then replace them. If that fails the quoted ones simply stay.
  const trail = useAsync(trailKey, (signal) => api.trail(id, { ...body, quick: true }, signal));
  const written = useAsync(trailKey, (signal) => api.trail(id, { ...body, quick: false }, signal));
  const better = written.status === "done" && written.data.model !== "template" ? written.data : undefined;

  if (detail.status === "error") return <ErrorBox error={detail.error} onRetry={() => setRetry((r) => r + 1)} />;
  if (detail.status !== "done") return <Loading label="Finding the entrance" />;
  const hole = detail.data;
  const { name, tags } = splitLabel(hole.label);

  return (
    <div className="space-y-[34px]">
      <header className="flex flex-wrap items-end justify-between gap-x-[34px] gap-y-[13px]">
        <h1 className="font-display text-4xl leading-none text-balance sm:text-6xl">{name}</h1>
        {search.interests.length > 0 && (
          <Link href={`/?${searchQuery(search)}`} className="text-sm text-ink-soft underline-offset-4 hover:text-accent hover:underline">
            ← Back to your rabbit holes
          </Link>
        )}
      </header>

      {trail.status === "error" ? (
        <ErrorBox error={trail.error} onRetry={() => setRetry((r) => r + 1)} />
      ) : (
        <Descent name={name} trail={trail.status === "done" ? trail.data : undefined} captions={captionsOf(better)} />
      )}

      <div className="grid gap-[55px] pt-[21px] lg:grid-cols-[8fr_5fr]">
        <div>
          {trail.status === "done" && <TrailView trail={better ?? trail.data} writing={written.status === "loading"} />}
          {trail.status === "loading" && <Loading label="Choosing the way down" />}
        </div>
        <aside className="space-y-[34px]">
          <section>
            <h2 className="font-display text-2xl">About this rabbit hole</h2>
            {hole.about && <p className="mt-[8px] text-ink-soft">{hole.about}</p>}
            <p className="mt-[13px] text-sm text-ink-soft">
              {hole.size} articles{tags && `: ${tags}`}. At its heart:{" "}
              <a href={hole.central_article.url} target="_blank" rel="noreferrer" className="text-accent underline underline-offset-4">
                {cleanTitle(hole.central_article.title)}
              </a>
            </p>
            <div className="mt-[21px]">
              <FeedbackButtons communityId={hole.id} seedTitles={seeds} surprise={search.surprise} />
            </div>
          </section>
          <section className="grid grid-cols-[auto_1fr] gap-x-[21px] border-t border-line pt-[21px]">
            <DepthMeter score={hole.rh_score} size="lg" />
            <div>
              <h2 className="font-display text-2xl">Why it&apos;s deep</h2>
              <p className="mb-[13px] mt-[5px] text-sm text-ink-soft">
                Compared with every other rabbit hole. Bars to the right are above average.
              </p>
              <DepthBreakdown breakdown={hole.rh_breakdown} />
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}

export default function HolePage() {
  return (
    <Suspense fallback={<Loading label="loading…" />}>
      <Hole />
    </Suspense>
  );
}
