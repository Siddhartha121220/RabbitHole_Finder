/** Runs one full-screen WebGL2 fragment shader on a canvas: no 3D library needed.
 *  `values` gives the uniforms for each frame; a frame is drawn only when they change, and
 *  only while the canvas is on screen. `uRes` is set here. Returns a clean-up function. */

const VERT = `#version 300 es
void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(p*2.-1.,0,1); }`;

function compile(gl: WebGL2RenderingContext, frag: string): WebGLProgram | null {
  const program = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, frag]] as const) {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) console.error("shader:", gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  return gl.getProgramParameter(program, gl.LINK_STATUS) ? program : null;
}

export function runShader(
  canvas: HTMLCanvasElement,
  frag: string,
  maxPixels: number,
  values: (now: number) => Record<string, number[]>,
): () => void {
  const gl = canvas.getContext("webgl2", { antialias: false, powerPreference: "low-power" });
  const program = gl && compile(gl, frag);
  if (!gl || !program) return () => {};
  gl.useProgram(program);
  const places = new Map<string, WebGLUniformLocation | null>();
  const set = (name: string, v: number[]) => {
    if (!places.has(name)) places.set(name, gl.getUniformLocation(program, name));
    const at = places.get(name) ?? null;
    if (v.length === 1) gl.uniform1f(at, v[0]!);
    else if (v.length === 2) gl.uniform2f(at, v[0]!, v[1]!);
    else gl.uniform3f(at, v[0]!, v[1]!, v[2]!);
  };
  let frame = 0;
  let drawn = "";
  const draw = (now: number) => {
    frame = requestAnimationFrame(draw);
    const { clientWidth: w, clientHeight: h } = canvas;
    const k = Math.min(1, Math.sqrt(maxPixels / Math.max(1, w * h)));
    const res = [Math.round(w * k), Math.round(h * k)] as const;
    const uniforms = values(now);
    const state = JSON.stringify([res, uniforms]);
    if (state === drawn || !res[0] || !res[1]) return;
    drawn = state;
    if (canvas.width !== res[0] || canvas.height !== res[1]) {
      [canvas.width, canvas.height] = res;
      gl.viewport(0, 0, res[0], res[1]);
    }
    set("uRes", [...res]);
    for (const [name, v] of Object.entries(uniforms)) set(name, v);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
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
}
