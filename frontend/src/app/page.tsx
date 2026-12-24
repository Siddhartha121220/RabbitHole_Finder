"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { InterestInput } from "@/components/InterestInput";
import { RabbitHoleCard } from "@/components/RabbitHoleCard";
import { ErrorBox, Loading } from "@/components/Status";
import { SurpriseSlider } from "@/components/SurpriseSlider";
import { Tunnel } from "@/components/Tunnel";
import { api } from "@/lib/api";
import { cleanTitle } from "@/lib/format";
import { readSearch, searchQuery } from "@/lib/query";
import { useAsync } from "@/lib/useAsync";
import { useSlowDrift } from "@/lib/useSlowDrift";

const EXAMPLES = [
  ["Chess", "Byzantine Empire"],
  ["Nikola Tesla", "Game theory"],
  ["Carnatic music", "Black hole"],
];

/** Shown until the first search. */
function HowItWorks() {
  return (
    <section className="grid gap-[34px] pt-[89px] lg:grid-cols-[5fr_8fr]">
      <h2 className="max-w-[14ch] font-display text-3xl leading-tight text-balance sm:text-5xl">
        Real wandering, not a list of popular pages.
      </h2>
      <dl className="grid gap-[34px] sm:grid-cols-3">
        {[
          ["Where readers go", "Three months of anonymous Wikipedia clicks show which pages people really move between."],
          ["How deep it gets", "Each rabbit hole is scored by how long readers stay inside once they fall in."],
          ["The way down", "You get a chain of pages, each linked from the last, with the sentence that connects them."],
        ].map(([title, text]) => (
          <div key={title} className="border-t border-ink pt-[13px]">
            <dt className="text-lg font-medium">{title}</dt>
            <dd className="mt-[8px] text-ink-soft">{text}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function Finder() {
  const router = useRouter();
  const params = useSearchParams();
  const search = readSearch(params);
  const [interests, setInterests] = useState(search.interests);
  const [surprise, setSurprise] = useState(search.surprise);
  const [retry, setRetry] = useState(0);
  const camera = useSlowDrift();

  const key = search.interests.length ? `${searchQuery(search)}#${retry}` : null;
  const result = useAsync(key, (signal) =>
    api.recommend({ interests: search.interests, surprise: search.surprise, k: 5 }, signal),
  );

  function submit(e: React.FormEvent) {
    e.preventDefault();
    if (interests.length) router.push(`/?${searchQuery({ interests, surprise })}`);
  }

  return (
    <>
      <section className="on-pit relative isolate overflow-hidden rounded-[21px] bg-pit px-5 pb-[144px] pt-[89px] text-bone sm:px-[55px] lg:pb-[233px] lg:pt-[144px]">
        <div className="absolute inset-0 -z-10">
          <Tunnel camera={camera} centerX={0.62} />
          <div className="absolute inset-0 bg-gradient-to-r from-pit via-pit/70 to-transparent max-sm:from-pit/55 max-sm:via-pit/55" />
        </div>
        <h1 className="max-w-[13ch] font-display text-5xl leading-[0.95] text-balance sm:text-7xl lg:text-[89px]">
          Find the next obsession, one burrow over.
        </h1>
        <p className="mt-[21px] max-w-[48ch] text-lg text-bone-soft">
          Name a few things you love. We follow where millions of Wikipedia readers actually wander and find the
          rabbit hole next door.
        </p>
      </section>

      <form
        onSubmit={submit}
        className="relative mx-3 -mt-[89px] grid gap-[34px] rounded-[21px] border border-line bg-card p-[21px] shadow-[0_21px_55px_-21px_hsl(222_8%_3%/.55)] sm:mx-[34px] sm:p-[34px] lg:grid-cols-[8fr_5fr]"
      >
        <div>
          <InterestInput value={interests} onChange={setInterests} />
          {interests.length === 0 && (
            <p className="mt-[13px] flex flex-wrap items-center gap-2 text-sm text-ink-soft">
              Or start with
              {EXAMPLES.map((set) => (
                <button
                  key={set.join()}
                  type="button"
                  onClick={() => setInterests(set)}
                  className="rounded-full border border-line px-3 py-1 text-ink hover:border-accent"
                >
                  {set.join(", ")}
                </button>
              ))}
            </p>
          )}
        </div>
        <div className="flex flex-col justify-between gap-[21px]">
          <SurpriseSlider value={surprise} onChange={setSurprise} />
          <button
            type="submit"
            disabled={!interests.length}
            className="rounded-full bg-accent px-5 py-3 font-medium text-card transition hover:opacity-85 disabled:opacity-40"
          >
            Dig
          </button>
        </div>
      </form>

      {result.status === "idle" && <HowItWorks />}
      {result.status === "loading" && <Loading label="digging through the click graph…" />}
      {result.status === "error" && <ErrorBox error={result.error} onRetry={() => setRetry((r) => r + 1)} />}
      {result.status === "done" && (
        <section aria-label="Recommended rabbit holes" className="pt-[55px]">
          <p className="mb-[34px] max-w-[80ch] text-sm text-ink-soft">
            Starting from {result.data.seeds.map((s) => cleanTitle(s.title)).join(", ")}.{" "}
            <a href={`/map?${searchQuery(search)}`} className="text-accent underline underline-offset-4">
              See them on the map
            </a>
          </p>
          {result.data.rabbit_holes.map((hole, rank) => (
            <RabbitHoleCard
              key={hole.id}
              hole={hole}
              rank={rank}
              surprise={search.surprise}
              seedTitles={result.data.seeds.map((s) => s.title)}
              href={`/hole/${hole.id}?${searchQuery(search, {
                b: hole.bridge_path.map((a) => String(a.id)),
                seed: result.data.seeds.map((s) => s.title),
              })}`}
            />
          ))}
        </section>
      )}
    </>
  );
}

export default function Home() {
  return (
    <Suspense fallback={<Loading label="loading…" />}>
      <Finder />
    </Suspense>
  );
}
