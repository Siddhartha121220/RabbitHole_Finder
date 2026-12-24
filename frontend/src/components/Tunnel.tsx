"use client";

import { useEffect, useRef, type RefObject } from "react";
import { FOCAL, SPACING } from "@/lib/burrow";

/** A ray-marched burrow in plain WebGL2 (no 3D library). `camera.current` is the depth to draw;
 *  a frame is only drawn when it changes. Without WebGL2 the parent's black shows through. */

const VERT = `#version 300 es
void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(p*2.-1.,0,1); }`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes, uCenter;
uniform float uZ, uTopics;
out vec4 color;
const float SPACING=${SPACING.toFixed(1)}, FOCAL=${FOCAL.toFixed(2)};

vec2 path(float z){ return vec2(sin(z*.21)*.9+sin(z*.13)*.6, cos(z*.17)*.7); }
float hash(vec3 p){ p=fract(p*.3183099+.1); p*=17.; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float noise(vec3 x){
  vec3 i=floor(x), f=fract(x); f=f*f*(3.-2.*f);
  return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),
             mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);
}
// Distance along the burrow to the nearest topic (large if there is none here).
float topic(float z){
  float k=clamp(floor(z/SPACING+.5),1.,max(uTopics,1.));
  return uTopics<.5 ? 99. : abs(z-k*SPACING);
}
// Distance to the wall: packed earth with strata, and a stone rim around each topic.
float wall(vec3 p){
  vec2 q=p.xy-path(p.z);
  float n=noise(vec3(q*1.7,p.z*1.1)), m=noise(vec3(q*5.,p.z*3.4));
  float strata=sin(p.z*3.4+n*5.+atan(q.y,q.x))*.05;
  float rim=.26*smoothstep(.42,.12,topic(p.z));
  return 1.75-length(q)-n*.42-m*.1-strata-rim;
}
void main(){
  vec2 uv=(gl_FragCoord.xy*2.-uRes)/uRes.y-uCenter;
  vec2 here=path(uZ);
  vec3 ro=vec3(here,uZ), rd=normalize(vec3(uv/FOCAL+(path(uZ+2.)-here)/2.,1.));
  float t=.1;
  for(int i=0;i<64;i++){ float d=wall(ro+rd*t); if(d<.004*t||t>22.) break; t+=d*.7; }
  float l=0.;
  if(t<22.){
    vec3 p=ro+rd*t; vec2 e=vec2(.03,0);
    float d=wall(p);
    vec3 n=normalize(vec3(wall(p+e.xyy)-d,wall(p+e.yxy)-d,wall(p+e.yyx)-d));
    float lantern=max(dot(n,-rd),0.)/(1.+t*t*.16);
    float lit=max(dot(n,normalize(vec3(path(p.z)-p.xy,-.6))),0.);
    float glow=lit*exp(-topic(p.z)*1.3)*exp(-t*.13);
    l=lantern*.34+glow*.72+.008;
    l*=.6+.8*noise(p*9.);
    l=pow(l,1.34);
  }
  l=l/(1.+l*.6);
  l*=1.-.21*dot(uv,uv)*.5;
  l+=(hash(vec3(gl_FragCoord.xy,uZ))-.5)*.018;
  // Shadows lean to hue 222, light to its opposite, 42.
  vec3 dark=vec3(.027,.029,.033), light=vec3(.97,.95,.91);
  color=vec4(mix(dark,light,clamp(l,0.,1.)),1);
}`;

function compile(gl: WebGL2RenderingContext): WebGLProgram | null {
  const program = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]] as const) {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (gl.getProgramParameter(program, gl.LINK_STATUS)) return program;
  console.error("tunnel shader:", gl.getProgramInfoLog(program));
  return null;
}

export function Tunnel(props: { camera: RefObject<number>; topics?: number; centerX?: number }) {
  const { camera, topics = 0, centerX = 0 } = props;
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const gl = canvas?.getContext("webgl2", { antialias: false, powerPreference: "low-power" });
    const program = gl && compile(gl);
    if (!canvas || !gl || !program) return;
    gl.useProgram(program);
    const at = (name: string) => gl.getUniformLocation(program, name);
    const [res, center, z, count] = [at("uRes"), at("uCenter"), at("uZ"), at("uTopics")];
    let frame = 0;
    let drawn = "";
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const { clientWidth: w, clientHeight: h } = canvas;
      // Soft rock does not need full resolution; about half a megapixel keeps laptops cool.
      const k = Math.min(1, Math.sqrt(520_000 / Math.max(1, w * h)));
      const [pw, ph] = [Math.round(w * k), Math.round(h * k)];
      const state = `${camera.current} ${pw} ${ph}`;
      if (state === drawn || !pw || !ph) return;
      drawn = state;
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
        gl.viewport(0, 0, pw, ph);
      }
      gl.uniform2f(res, pw, ph);
      gl.uniform2f(center, (centerX * pw) / ph, 0);
      gl.uniform1f(z, camera.current);
      gl.uniform1f(count, topics);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    // Only animate while on screen.
    const seen = new IntersectionObserver(([entry]) => {
      cancelAnimationFrame(frame);
      if (entry?.isIntersecting) frame = requestAnimationFrame(draw);
    });
    seen.observe(canvas);
    return () => {
      seen.disconnect();
      cancelAnimationFrame(frame);
      gl.deleteProgram(program);
    };
  }, [camera, topics, centerX]);

  return <canvas ref={ref} aria-hidden className="absolute inset-0 h-full w-full" />;
}
