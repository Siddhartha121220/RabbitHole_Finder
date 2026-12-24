"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { TrailOut } from "@/lib/api";
import { cameraAt, project, schedule, topicAt } from "@/lib/burrow";
import { cleanTitle } from "@/lib/format";
import { Tunnel } from "./Tunnel";

const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const NONE: TrailOut["steps"] = [];

/** The trail as a film: fly down the burrow and stop at each topic. Plays like a video
 *  (play, pause, seek, full screen). While `trail` is missing it just drifts along the entrance.
 *  `captions` replaces the trail's own (by article id) without restarting the film. */
export function Descent(props: { name: string; trail?: TrailOut; captions?: Map<number, string> }) {
  const { name, trail, captions } = props;
  const steps = trail?.steps ?? NONE;
  const legs = useMemo(() => schedule(steps.map((s) => s.why.length)), [steps]);
  const end = legs.at(-1)?.leave ?? 0;

  const [playing, setPlaying] = useState(() => typeof window === "undefined" || !reducedMotion());
  const [active, setActive] = useState(0);
  const time = useRef(0);
  const camera = useRef(0);
  const start = useRef(0);
  const stage = useRef<HTMLDivElement>(null);
  const cards = useRef<(HTMLLIElement | null)[]>([]);
  const seek = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let frame = 0;
    let last = performance.now();
    const still = reducedMotion();
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (!legs.length) {
        // Waiting for the trail: creep forward, never as far as the first topic.
        if (!still) camera.current = 2.4 * (1 - Math.exp(-(time.current += dt) / 21));
        return;
      }
      if (playing) time.current = Math.min(end, time.current + dt);
      const t = time.current;
      camera.current = cameraAt(t, legs, start.current);
      const { clientWidth: width = 0, clientHeight: height = 0 } = stage.current ?? {};
      const half = height / 2;
      cards.current.forEach((card, i) => {
        if (!card) return;
        const p = project(i, camera.current);
        // On narrow screens keep the whole caption inside the frame.
        const room = Math.max(0, (width - card.offsetWidth * p.scale) / 2 - 8);
        const x = Math.max(-room, Math.min(room, p.x * half));
        card.style.opacity = String(p.opacity);
        card.style.visibility = p.opacity > 0 ? "visible" : "hidden";
        card.style.transform = `translate(-50%,-50%) translate(${x}px,${-p.y * half}px) scale(${p.scale})`;
      });
      if (seek.current) seek.current.value = String(t);
      setActive(topicAt(t, legs));
      if (t >= end) setPlaying(false);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [legs, end, playing]);

  // The trail has arrived: start the film from where the camera is waiting.
  useEffect(() => {
    start.current = camera.current;
    time.current = legs.length && reducedMotion() ? legs[0]!.arrive : 0;
  }, [legs]);

  const goTo = (i: number) => {
    const leg = legs[Math.max(0, Math.min(legs.length - 1, i))];
    if (leg) time.current = leg.arrive;
  };
  const toggle = () => {
    if (!playing && time.current >= end) time.current = 0;
    setPlaying(!playing);
  };
  const button = "rounded-full px-3 py-2 text-sm text-bone hover:bg-bone/15 disabled:opacity-30";

  return (
    <section
      ref={stage}
      aria-label={`Fly down the ${name} rabbit hole`}
      className="on-pit relative h-[72svh] min-h-[27rem] overflow-hidden rounded-[21px] bg-pit text-bone"
      data-testid="descent"
    >
      <Tunnel camera={camera} topics={steps.length} />
      {!steps.length && (
        <p role="status" className="absolute inset-0 grid place-content-center px-6 text-center text-bone-soft">
          Finding the way down
        </p>
      )}

      <ol className="contents">
        {steps.map((s, i) => (
          <li
            key={s.id}
            ref={(el) => {
              cards.current[i] = el;
            }}
            aria-hidden={i !== active}
            className="invisible absolute left-1/2 top-[46%] w-[min(34rem,84vw)] text-center will-change-transform"
          >
            <div className="absolute -inset-x-[21%] -inset-y-[55%] -z-10 bg-[radial-gradient(closest-side,rgb(7_7_8/.92),rgb(7_7_8/.79)_55%,transparent)]" />
            <a
              href={s.url}
              target="_blank"
              rel="noreferrer"
              tabIndex={i === active ? 0 : -1}
              className="font-display text-3xl leading-tight text-balance underline-offset-8 hover:underline sm:text-5xl"
            >
              {cleanTitle(s.title)}
            </a>
            <p className="mt-3 line-clamp-6 text-pretty text-bone">{captions?.get(s.id) ?? s.why}</p>
          </li>
        ))}
      </ol>

      {steps.length > 0 && (
        <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-pit via-pit/80 to-transparent px-3 pb-3 pt-14 sm:px-5">
          <div className="relative h-5">
            <input
              ref={seek}
              type="range"
              min={0}
              max={end}
              step={0.1}
              defaultValue={0}
              onChange={(e) => {
                time.current = Number(e.target.value);
              }}
              aria-label="Position in the descent"
              aria-valuetext={`Topic ${active + 1} of ${steps.length}: ${cleanTitle(steps[active]?.title ?? "")}`}
              className="absolute inset-0 w-full accent-bone"
            />
          </div>
          <div className="flex items-center gap-1">
            <button type="button" onClick={toggle} className={button}>
              {playing ? "Pause" : "Play"}
            </button>
            <button type="button" onClick={() => goTo(active - 1)} disabled={active === 0} className={button} aria-label="Previous topic">
              ←
            </button>
            <button type="button" onClick={() => goTo(active + 1)} disabled={active === steps.length - 1} className={button} aria-label="Next topic">
              →
            </button>
            <p className="min-w-0 flex-1 truncate px-2 text-sm text-bone-soft">
              {active + 1} of {steps.length}
              <span className="max-sm:hidden">, {cleanTitle(steps[active]?.title ?? "")}</span>
            </p>
            <button
              type="button"
              onClick={() => (document.fullscreenElement ? document.exitFullscreen() : stage.current?.requestFullscreen?.())}
              className={button}
            >
              Full screen
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
