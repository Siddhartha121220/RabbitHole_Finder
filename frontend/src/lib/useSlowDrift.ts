import { useEffect, useRef } from "react";

/** Camera depth that creeps forward for the hero tunnel; still under reduced motion. */
export function useSlowDrift(speed = 0.34) {
  const camera = useRef(3);
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let frame = 0;
    const from = performance.now();
    const tick = (now: number) => {
      camera.current = 3 + ((now - from) / 1000) * speed;
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [speed]);
  return camera;
}
