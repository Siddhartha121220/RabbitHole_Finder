// Geometry and timing of the flight down the burrow. The shader in Tunnel.tsx draws the same
// path, so topics placed with project() sit inside the 3D walls. One unit = about one metre.

export const SPACING = 9; // distance between topics
export const STOP = 2.6; // the camera halts this far in front of a topic
export const FOCAL = 1.3;
const TRAVEL = 3.4; // seconds between topics
const DRIFT = 0.45; // creep forward while a topic is being read
const GOLDEN_ANGLE = (137.508 * Math.PI) / 180;

/** Centre line of the burrow at depth z. Keep in step with path() in Tunnel.tsx. */
export const path = (z: number): [number, number] => [
  Math.sin(z * 0.21) * 0.9 + Math.sin(z * 0.13) * 0.6,
  Math.cos(z * 0.17) * 0.7,
];

export type Leg = { arrive: number; leave: number }; // seconds

/** When each topic is reached and left; longer captions are held longer. */
export function schedule(captionLengths: number[]): Leg[] {
  let t = 0;
  return captionLengths.map((n) => {
    const arrive = t + TRAVEL;
    t = arrive + 2.5 + Math.min(n, 260) / 34;
    return { arrive, leave: t };
  });
}

const stopAt = (i: number) => SPACING * (i + 1) - STOP;
const ease = (x: number) => (x < 0.5 ? 4 * x ** 3 : 1 - (2 - 2 * x) ** 3 / 2);

/** Camera depth at time t; `start` is where the wait for the trail left the camera. */
export function cameraAt(t: number, legs: Leg[], start = 0): number {
  for (const [i, leg] of legs.entries()) {
    if (t < leg.arrive) {
      const from = i === 0 ? start : stopAt(i - 1) + DRIFT;
      const x = 1 - (leg.arrive - t) / TRAVEL;
      return from + (stopAt(i) - from) * ease(Math.max(0, x));
    }
    if (t <= leg.leave) return stopAt(i) + (DRIFT * (t - leg.arrive)) / (leg.leave - leg.arrive);
  }
  return legs.length ? stopAt(legs.length - 1) + DRIFT : 0;
}

/** Topic being approached or read at time t. */
export function topicAt(t: number, legs: Leg[]): number {
  const i = legs.findIndex((leg) => t <= leg.leave);
  return i === -1 ? legs.length - 1 : i;
}

/** Screen position of topic i seen from depth c, in half-heights from the centre, plus its
 *  scale (1 at the stop) and opacity. Topics spiral round the burrow by the golden angle. */
export function project(i: number, c: number): { x: number; y: number; scale: number; opacity: number } {
  const z = SPACING * (i + 1);
  const d = z - c;
  if (d < 0.6) return { x: 0, y: 0, scale: 1, opacity: 0 };
  const [px, py] = path(z);
  const [cx, cy] = path(c);
  const [ax, ay] = path(c + 2);
  const x = px + Math.cos(i * GOLDEN_ANGLE) * 0.3;
  const y = py + Math.sin(i * GOLDEN_ANGLE) * 0.2;
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  return {
    x: FOCAL * ((x - cx) / d - (ax - cx) / 2),
    y: FOCAL * ((y - cy) / d - (ay - cy) / 2),
    scale: STOP / d,
    opacity: Math.min(clamp((8 - d) / 4), clamp((d - 0.9) / 1)),
  };
}
