"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";
import { InterestInput } from "@/components/InterestInput";
import { RabbitHoleCard } from "@/components/RabbitHoleCard";
import { ErrorBox, Loading } from "@/components/Status";
import { SurpriseSlider } from "@/components/SurpriseSlider";
import { Warren } from "@/components/Warren";
import { api } from "@/lib/api";
import { cleanTitle } from "@/lib/format";
import { readSearch, searchQuery } from "@/lib/query";
import { useAsync } from "@/lib/useAsync";

const EXAMPLES = [
  ["Chess", "Byzantine Empire"],
  ["Nikola Tesla", "Game theory"],
  ["Carnatic music", "Black hole"],
];

/** Shown until the first search. */
function HowItWorks() {
  return (
    <section className="grid gap-[34px] pt-[89px] lg:grid-cols-[5fr_8fr]">
      <h2 className="clear-lines w-fit max-w-[14ch] self-start font-display text-3xl leading-tight text-balance sm:text-5xl">
        Real wandering, not a list of popular pages.
      </h2>
      <dl className="grid gap-[34px] sm:grid-cols-3">
        {[
          ["Where readers go", "Three months of anonymous Wikipedia clicks show which pages people really move between."],
          ["How deep it gets", "Each rabbit hole is scored by how long readers stay inside once they fall in."],
          ["The way down", "You get a chain of pages, each linked from the last, with the sentence that connects them."],
        ].map(([title, text]) => (
          <div key={title} className="clear-lines self-start border-t border-ink pt-[13px]">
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
      <Warren />
      <section className="pb-[55px] pt-[89px] lg:pt-[144px]">
        <h1 className="clear-lines max-w-[6.6em] font-display text-5xl leading-[0.95] sm:text-7xl lg:text-[89px]">
          Find the next obsession, one burrow over.
        </h1>
        <p className="clear-lines mt-[21px] w-fit max-w-[48ch] text-lg">
          Name a few things you love. We follow where millions of Wikipedia readers actually wander and find the
          rabbit hole next door.
        </p>
      </section>

      <form
        onSubmit={submit}
        className="grid gap-[34px] rounded-[21px] border border-line bg-card p-[21px] shadow-[0_21px_55px_-21px_hsl(222_8%_3%/.55)] sm:p-[34px] lg:grid-cols-[8fr_5fr]"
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
        <section aria-label="Recommended rabbit holes" className="clear-lines mt-[55px]">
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
