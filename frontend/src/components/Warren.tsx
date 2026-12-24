"use client";

import { useEffect, useRef } from "react";
import { runShader } from "@/lib/shader";

/** Animated backdrop filling the window: a warren seen from above. Contour lines flow without
 *  end into slowly drifting holes, and dip towards the pointer. Drawn as light lines on
 *  transparency; the light theme inverts them (see --pattern in globals.css). */

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform vec3 uPointer; // x, y, strength
uniform float uTime, uFade;
out vec4 color;

float hash(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float noise(vec2 p){
  vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);
}
void main(){
  vec2 p=(gl_FragCoord.xy*2.-uRes)/uRes.y;
  float wide=uRes.x/uRes.y, t=uTime;
  // Uneven ground, always shifting a little.
  p+=.21*(vec2(noise(p*1.3+t*.05),noise(p*1.3+8.-t*.05))-.5);
  float ground=noise(p*.8+t*.034)*.89+noise(p*2.1-t*.03)*.21;
  float turnA=0., turnB=0., open=1.;
  for(int i=0;i<5;i++){
    float k=float(i), a=k*2.39996+.6; // golden angle, so holes never line up
    vec2 c=vec2(cos(a)*wide,sin(a))*sqrt((k+.5)/5.)*.96;
    c+=.13*vec2(sin(t*.13+k*2.),cos(t*.11+k*3.));
    vec2 d=p-c; float r=length(d), size=.34-.034*k;
    ground+=size*log(r+.02)*exp(-r*.8);
    // Five spiral arms per hole. The angle is taken twice, half a turn apart, to hide its seam.
    float s=mod(k,2.)<.5?1.:-1.;
    turnA+=s*atan(d.y,d.x); turnB+=s*atan(-d.y,-d.x);
    open*=smoothstep(.013,.144,r);
  }
  ground+=uPointer.z*.21*log(length(p-uPointer.xy)+.08);
  float level=ground*21.+t*.55, arms=5./6.2831853;
  float v=level+turnA*arms;
  float w=max(min(fwidth(v),fwidth(level+turnB*arms)),1e-4);
  float edge=abs(fract(v)-.5);
  float major=step(mod(floor(v)+.5,5.),1.);         // every fifth line is a strong one
  float line=1.-smoothstep(.55+major*.5,1.6+major*.5,edge/w);
  line*=1.-smoothstep(.3,.8,w);                       // too dense to resolve: fade out
  float light=smoothstep(.2,.8,noise(p*.9+vec2(t*.08,-t*.05))); // light drifting over it
  float a=line*mix(.21,.89,major)*mix(.34,1.,light)*open*uFade;
  color=vec4(vec3(.95,.93,.89)*a,a);
}`;

export function Warren() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const target = [0, 0, 0];
    const pointer = [0, 0, 0];
    const move = (e: PointerEvent) => {
      const { innerWidth: w, innerHeight: h } = window;
      if (e.pointerType !== "mouse" || still) return;
      target.splice(0, 3, (e.clientX * 2 - w) / h, 1 - (e.clientY * 2) / h, 1);
      if (!pointer[2]) pointer.splice(0, 2, target[0]!, target[1]!);
    };
    window.addEventListener("pointermove", move);
    const stop = runShader(canvas, FRAG, 1_300_000, (now) => {
      for (const i of [0, 1, 2]) pointer[i]! += (target[i]! - pointer[i]!) * 0.05;
      // Quieter once the reader has scrolled down to the text.
      const fade = 1 - 0.66 * Math.min(1, window.scrollY / (window.innerHeight * 0.55));
      return { uTime: [still ? 34 : 34 + now / 1000], uPointer: [...pointer], uFade: [fade] };
    });
    return () => {
      window.removeEventListener("pointermove", move);
      stop();
    };
  }, []);
  return (
    <canvas ref={ref} aria-hidden style={{ filter: "var(--pattern)" }} className="pointer-events-none fixed inset-0 -z-10 h-full w-full" />
  );
}
