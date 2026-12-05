/* Hero figure: the Cora adjacency matrix stored densely, then only its nonzeros.
   A burn front removes the dense storage from the bottom up; each nonzero lights up
   when the front reaches it. WebGL2 with a 2D-canvas fallback. Hovering a row reads
   out its nonzeros. The animation plays once and stops on its last frame. */
(function () {
  "use strict";
  const root = document.documentElement;
  const fig = document.getElementById("spy");
  const data = window.SCORCH_CORA;
  if (!fig || !data) return;

  let canvas = fig.querySelector("canvas");
  const readout = document.getElementById("spy-readout");
  const replayBtn = document.getElementById("spy-replay");
  const rowsDense = document.getElementById("spy-row-dense");
  const rowsCsr = document.getElementById("spy-row-csr");
  const light = () => root.dataset.theme === "light";

  // ---- data ----
  function decode(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Uint16Array(u8.buffer);
  }
  const n = data.n, nnz = data.nnz;
  const pairs = decode(data.rcm);
  const rowptr = new Int32Array(n + 1);
  for (let k = 0; k < nnz; k++) rowptr[pairs[2 * k] + 1]++;
  for (let i = 0; i < n; i++) rowptr[i + 1] += rowptr[i];

  // ---- timeline ----
  const T_FADE = 0.55, T0 = 0.75, DUR = 3.4, T_END = T0 + DUR + 1.6;
  const frontF = (x) => 0.055 * Math.sin(6.3 * x + 1.3) + 0.03 * Math.sin(15.7 * x + 0.4) + 0.016 * Math.sin(37.9 * x + 2.1);
  const ease = (s) => (s < 0.5 ? 2 * s * s : 1 - 2 * (1 - s) * (1 - s));
  const easeInv = (p) => (p < 0.5 ? Math.sqrt(p / 2) : 1 - Math.sqrt((1 - p) / 2));
  const progressAt = (t) => (t <= T0 ? 0 : t >= T0 + DUR ? 1 : ease((t - T0) / DUR));

  // Ignition time of each nonzero: when the front height P*1.3 - 0.15 + f(x) reaches it.
  const ign = new Float32Array(nnz);
  const rc = new Float32Array(2 * nnz);
  for (let k = 0; k < nnz; k++) {
    const r = pairs[2 * k], c = pairs[2 * k + 1];
    rc[2 * k] = r; rc[2 * k + 1] = c;
    const x = (c + 0.5) / n, h = 1 - (r + 0.5) / n;
    const P = Math.min(1, Math.max(0, (h - frontF(x) + 0.15) / 1.3));
    ign[k] = T0 + DUR * easeInv(P) + 0.02;
  }

  // ---- state ----
  let t = 0, playing = false, startTs = 0, hoverRow = -1, raf = 0;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---- particles (ash and sparks) ----
  const MAXP = 1400;
  const ps = { x: new Float32Array(MAXP), y: new Float32Array(MAXP), vx: new Float32Array(MAXP), vy: new Float32Array(MAXP),
    life: new Float32Array(MAXP), max: new Float32Array(MAXP), size: new Float32Array(MAXP), seed: new Float32Array(MAXP), count: 0, next: 0 };
  // ---- rendering backends ----
  let R = null;
  try { R = makeGL(); } catch (e) { console.warn("WebGL2 unavailable, using 2D canvas", e); }
  if (!R) {
    // a canvas that already holds a WebGL context cannot give a 2D one
    const fresh = canvas.cloneNode(true);
    canvas.replaceWith(fresh);
    canvas = fresh;
    R = make2D();
  }

  function rect() {
    const w = canvas.width, h = canvas.height;
    const pad = Math.round(Math.min(w, h) * 0.0);
    const s = Math.min(w, h) - 2 * pad;
    return [Math.round((w - s) / 2), Math.round((h - s) / 2), s, s];
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const b = canvas.getBoundingClientRect();
    const w = Math.max(2, Math.round(b.width * dpr)), h = Math.max(2, Math.round(b.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
      R.resize(w, h, dpr);
    }
    R.draw(t);
  }

  function spawn(P, dt, rr) {
    if (P <= 0 || P >= 1) return;
    const rate = 260 * Math.sin(Math.PI * Math.min(1, P * 1.1)) + 40;
    let k = Math.floor(rate * dt + Math.random());
    while (k-- > 0) {
      const x = Math.random();
      const h = P * 1.3 - 0.15 + frontF(x);
      if (h <= 0 || h >= 1) continue;
      const i = ps.next; ps.next = (ps.next + 1) % MAXP; ps.count = Math.min(MAXP, ps.count + 1);
      ps.x[i] = rr[0] + x * rr[2];
      ps.y[i] = rr[1] + (1 - h) * rr[3];
      ps.vx[i] = (Math.random() - 0.5) * 0.02 * rr[2];
      ps.vy[i] = -(0.03 + Math.random() * 0.09) * rr[3];
      ps.max[i] = 0.9 + Math.random() * 1.8;
      ps.life[i] = ps.max[i];
      ps.size[i] = (0.8 + Math.random() * 1.8) * (rr[2] / 700);
      ps.seed[i] = Math.random() * 100;
    }
  }
  function stepParticles(dt, rr) {
    let alive = 0;
    for (let i = 0; i < MAXP; i++) {
      if (ps.life[i] <= 0) continue;
      ps.life[i] -= dt;
      const sway = Math.sin(t * 2.3 + ps.seed[i]) * 0.012 * rr[2];
      ps.x[i] += (ps.vx[i] + sway) * dt;
      ps.y[i] += ps.vy[i] * dt;
      ps.vy[i] *= 0.995;
      if (ps.life[i] > 0) alive++;
    }
    return alive;
  }

  // ---- loop ----
  function frame(ts) {
    const now = ts / 1000;
    const dt = Math.min(0.05, now - (frame.last || now));
    frame.last = now;
    t = now - startTs;
    const rr = rect();
    spawn(progressAt(t), dt, rr);
    const alive = stepParticles(dt, rr);
    R.draw(t);
    updateStage(t);
    if (t < T_END || alive > 0) raf = requestAnimationFrame(frame);
    else { playing = false; raf = 0; fig.classList.add("is-done"); }
  }
  function play() {
    cancelAnimationFrame(raf);
    for (let i = 0; i < MAXP; i++) ps.life[i] = 0;
    fig.classList.remove("is-done", "is-waiting");
    playing = true; frame.last = 0;
    startTs = performance.now() / 1000;
    raf = requestAnimationFrame(frame);
  }
  function showFinal() {
    cancelAnimationFrame(raf); playing = false;
    t = T_END + 10; fig.classList.remove("is-waiting"); fig.classList.add("is-done");
    R.draw(t); updateStage(t);
  }
  function showStart() {
    t = 0.0001 + T_FADE; fig.classList.add("is-waiting");
    R.draw(t); updateStage(t);
  }
  let lastStage = -1;
  function updateStage(tt) {
    const s = tt < T0 + DUR * 0.92 ? 0 : 1;
    if (s === lastStage) return;
    lastStage = s;
    if (rowsDense) rowsDense.classList.toggle("is-current", s === 0);
    if (rowsCsr) rowsCsr.classList.toggle("is-current", s === 1);
  }

  // ---- hover readout ----
  const fmt = (v) => v.toLocaleString("en-US");
  function describeRow(r) {
    const a = rowptr[r], b = rowptr[r + 1], k = b - a;
    if (k === 0) return `Row ${fmt(r)} has no nonzeros.`;
    const cols = [];
    for (let p = a; p < Math.min(b, a + 6); p++) cols.push(fmt(pairs[2 * p + 1]));
    let list;
    if (k === 1) list = `column ${cols[0]}`;
    else if (k <= 6) list = `columns ${cols.slice(0, -1).join(", ")} and ${cols[cols.length - 1]}`;
    else list = `columns ${cols.join(", ")} and ${k - 6} more`;
    const where = k === 1 ? `it is entry ${fmt(a)}` : `they are entries ${fmt(a)} to ${fmt(b - 1)}`;
    return `Row ${fmt(r)} has ${k} nonzero${k === 1 ? "" : "s"}, in ${list}. In CSR ${where} of crd.`;
  }
  function onMove(ev) {
    const b = canvas.getBoundingClientRect();
    const dpr = canvas.width / b.width;
    const rr = rect();
    const x = (ev.clientX - b.left) * dpr - rr[0], y = (ev.clientY - b.top) * dpr - rr[1];
    let r = -1;
    if (x >= 0 && y >= 0 && x <= rr[2] && y <= rr[3]) r = Math.min(n - 1, Math.floor((y / rr[3]) * n));
    if (r !== hoverRow) {
      hoverRow = r;
      if (readout) readout.textContent = r < 0 ? readout.dataset.idle : describeRow(r);
      if (!playing) R.draw(t);
    }
  }
  // Mouse and pen: the row under the pointer. Touch: the row last tapped, kept after
  // the finger lifts (touch pointers leave the element on pointerup).
  canvas.addEventListener("pointermove", (ev) => { if (ev.pointerType !== "touch") onMove(ev); });
  canvas.addEventListener("pointerdown", onMove);
  canvas.addEventListener("pointerleave", (ev) => {
    if (ev.pointerType === "touch") return;
    hoverRow = -1; if (readout) readout.textContent = readout.dataset.idle; if (!playing) R.draw(t);
  });
  if (readout && matchMedia("(hover: none)").matches) {
    readout.dataset.idle = "Tap a row to list its nonzeros.";
    readout.textContent = readout.dataset.idle;
  }

  if (replayBtn) replayBtn.addEventListener("click", () => (reduce ? showFinal() : play()));

  // ---- start ----
  new ResizeObserver(resize).observe(canvas);
  resize();
  if (reduce) showFinal();
  else {
    showStart();
    const go = () => {
      const io = new IntersectionObserver((es) => {
        if (es.some((e) => e.isIntersecting)) { io.disconnect(); setTimeout(play, 250); }
      }, { threshold: 0.35 });
      io.observe(canvas);
    };
    (document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve()).then(go);
  }
  window.addEventListener("scorch:theme", () => R.draw(t));

  // =====================================================================
  // WebGL2 backend
  // =====================================================================
  function makeGL() {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) return null;
    const floatOK = !!gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("OES_texture_float_linear");
    const ACC_SCALE = floatOK ? 1.0 : 0.2;

    const VS_QUAD = `#version 300 es
      in vec2 a; out vec2 v_uv;
      void main(){ v_uv = vec2(a.x*0.5+0.5, 0.5-a.y*0.5); gl_Position = vec4(a,0.,1.); }`;

    const VS_PTS = `#version 300 es
      in vec2 a_rc; in float a_ign;
      uniform vec4 u_rect; uniform vec2 u_res; uniform float u_n, u_time, u_size, u_hoverRow;
      out float v_I; out float v_hov;
      void main(){
        vec2 px = u_rect.xy + (vec2(a_rc.y, a_rc.x) + 0.5) / u_n * u_rect.zw;
        gl_Position = vec4(px.x / u_res.x * 2. - 1., 1. - px.y / u_res.y * 2., 0., 1.);
        float dt = u_time - a_ign;
        float lit = step(0., dt);
        v_I = lit * (1.0 + 2.6 * exp(-max(dt,0.) * 3.2));
        v_hov = (u_hoverRow >= 0. && abs(a_rc.x - u_hoverRow) < 0.5) ? 1.0 : 0.0;
        float s = u_size * (1.0 + 1.4 * lit * exp(-max(dt,0.) * 4.0));
        if (v_hov > 0.5) s = max(s * 2.4, 5.0);
        gl_PointSize = lit > 0.5 ? s : 0.0;
      }`;
    const FS_PTS = `#version 300 es
      precision highp float;
      in float v_I; in float v_hov; uniform float u_scale; out vec4 o;
      void main(){
        float r = length(gl_PointCoord - 0.5) * 2.0;
        float a = 1.0 - smoothstep(0.35, 1.0, r);
        o = vec4(v_I * a * u_scale, v_hov * a * u_scale, 0., 1.);
      }`;

    const FS_DOWN = `#version 300 es
      precision highp float; in vec2 v_uv; uniform sampler2D u_tex; out vec4 o;
      void main(){ o = texture(u_tex, vec2(v_uv.x, 1.0 - v_uv.y)); }`;
    const FS_BLUR = `#version 300 es
      precision highp float; in vec2 v_uv; uniform sampler2D u_tex; uniform vec2 u_dir; out vec4 o;
      void main(){
        vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
        vec4 s = texture(u_tex, uv) * 0.2270270270;
        s += (texture(u_tex, uv + u_dir * 1.3846153846) + texture(u_tex, uv - u_dir * 1.3846153846)) * 0.3162162162;
        s += (texture(u_tex, uv + u_dir * 3.2307692308) + texture(u_tex, uv - u_dir * 3.2307692308)) * 0.0702702703;
        o = s;
      }`;

    const FS_COMP = `#version 300 es
      precision highp float;
      in vec2 v_uv; out vec4 o;
      uniform sampler2D u_acc, u_blur;
      uniform vec2 u_res; uniform vec4 u_rect;
      uniform float u_P, u_time, u_dense, u_light, u_dpr, u_hoverY, u_scale;
      float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
      float noise(vec2 p){ vec2 i = floor(p), f = fract(p);
        float a = hash(i), b = hash(i + vec2(1,0)), c = hash(i + vec2(0,1)), d = hash(i + vec2(1,1));
        vec2 u = f * f * (3. - 2. * f); return mix(mix(a,b,u.x), mix(c,d,u.x), u.y); }
      float fbm(vec2 p){ float s = 0., a = .5; for (int k = 0; k < 5; k++){ s += a * noise(p); p *= 2.03; a *= .5; } return s; }
      float frontF(float x){ return 0.055*sin(6.3*x+1.3) + 0.03*sin(15.7*x+0.4) + 0.016*sin(37.9*x+2.1); }
      vec3 heat(float t){
        t = clamp(t, 0., 1.); float s = t * 6.;
        vec3 c0 = vec3(.165,.035,.016), c1 = vec3(.43,.086,.024), c2 = vec3(.77,.165,.055), c3 = vec3(.95,.333,.106),
             c4 = vec3(1.,.604,.18), c5 = vec3(1.,.882,.639), c6 = vec3(1.,.97,.9);
        if (s < 1.) return mix(c0,c1,s); if (s < 2.) return mix(c1,c2,s-1.); if (s < 3.) return mix(c2,c3,s-2.);
        if (s < 4.) return mix(c3,c4,s-3.); if (s < 5.) return mix(c4,c5,s-4.); return mix(c5,c6,s-5.);
      }
      void main(){
        vec2 px = v_uv * u_res;
        vec2 q = (px - u_rect.xy) / u_rect.zw;
        bool L = u_light > 0.5;
        vec3 bg = L ? vec3(.953,.953,.941) : vec3(.086,.067,.051);
        vec3 col = bg;
        bool inside = q.x >= 0. && q.y >= 0. && q.x <= 1. && q.y <= 1.;
        float actv = step(0.0005, u_P) * (1.0 - smoothstep(1.02, 1.12, u_P));
        if (inside) {
          float h = 1.0 - q.y;
          float fh = u_P * 1.3 - 0.15 + frontF(q.x);
          float rag = (fbm(q * vec2(34., 26.) + u_time * 0.15) - 0.5) * 0.04;
          float d = (fh + rag) - h;
          ivec2 ip = ivec2(floor(gl_FragCoord.xy / max(1.0, floor(u_dpr + 0.5))));
          float dotm = (ip.x % 3 != 2 && ip.y % 3 != 2) ? 1.0 : 0.0;
          vec3 grain = L ? vec3(.79,.79,.77) : vec3(.24,.195,.16);
          vec3 unb = mix(bg, grain, dotm * u_dense * 0.85);
          float pre = exp(-max(-d, 0.) / 0.045) * step(d, 0.) * actv;
          unb = mix(unb, L ? vec3(.62,.47,.36) : vec3(.10,.055,.03), pre * 0.75);
          vec3 burned = L ? vec3(.975,.975,.968) : vec3(.064,.049,.038);
          burned *= L ? 1.0 : (0.9 + 0.2 * fbm(q * 220.));
          col = d > 0. ? burned : unb;
          if (!L) {
            float sp = fbm(q * 95. + 3.1);
            float res = smoothstep(0.6, 0.86, sp) * exp(-max(d, 0.) / 0.045) * step(0., d) * actv;
            col += heat(0.25 + 0.5 * res) * res * 0.9;
          }
          float edge = exp(-abs(d) / (0.0045 + 0.004 * fbm(q * 60.))) * actv;
          float wide = exp(-abs(d) / 0.028) * actv;
          if (!L) col += heat(0.5 + 0.5 * edge) * (edge * 1.35 + wide * 0.32);
          else col = mix(col, vec3(.86,.26,.08), clamp(edge * 1.1, 0., 1.));
        }
        vec2 tuv = vec2(v_uv.x, 1.0 - v_uv.y);
        vec4 acc = texture(u_acc, tuv) / u_scale;
        vec4 bl = texture(u_blur, tuv) / u_scale;
        if (!L) {
          float e = 1.0 - exp(-acc.r * 0.85);
          float g = 1.0 - exp(-bl.r * 1.6);
          col += heat(0.38 + 0.62 * e) * e * 1.1 + heat(0.3 + 0.45 * g) * g * 0.6;
          col = mix(col, vec3(1., .975, .93), clamp(acc.g, 0., 1.));
        } else {
          float e = 1.0 - exp(-acc.r * 1.3);
          float g = 1.0 - exp(-bl.r * 1.2);
          col = mix(col, vec3(.84,.2,.07), clamp(e + g * 0.25, 0., 1.));
          col = mix(col, vec3(.11,.11,.12), clamp(acc.g, 0., 1.));
        }
        if (u_hoverY >= 0. && inside) {
          float dy = abs(q.y - u_hoverY) * u_rect.w;
          float line = 1.0 - smoothstep(0.0, 1.2 * u_dpr, dy);
          col = mix(col, L ? vec3(.1) : vec3(1., .95, .88), line * 0.2);
        }
        o = vec4(col, 1.0);
      }`;

    const VS_ASH = `#version 300 es
      in vec2 a_p; in float a_l; in float a_s;
      uniform vec2 u_res; out float v_l;
      void main(){ v_l = a_l; gl_Position = vec4(a_p.x / u_res.x * 2. - 1., 1. - a_p.y / u_res.y * 2., 0., 1.);
        gl_PointSize = a_l > 0. ? a_s * (0.6 + 0.6 * a_l) : 0.; }`;
    const FS_ASH = `#version 300 es
      precision highp float; in float v_l; uniform float u_light; out vec4 o;
      void main(){
        float r = length(gl_PointCoord - 0.5) * 2.0;
        float a = (1.0 - smoothstep(0.2, 1.0, r)) * clamp(v_l, 0., 1.);
        vec3 hot = vec3(1., .72, .35), cool = vec3(.85, .25, .07);
        vec3 c = mix(cool, hot, clamp(v_l * 1.4 - 0.2, 0., 1.));
        if (u_light > 0.5) c = mix(vec3(.45,.4,.37), vec3(.85,.3,.1), clamp(v_l, 0., 1.));
        o = vec4(c * a, a);
      }`;

    function sh(type, src) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    function prog(vs, fs) {
      const p = gl.createProgram();
      gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = {}; const nU = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < nU; i++) { const info = gl.getActiveUniform(p, i); u[info.name] = gl.getUniformLocation(p, info.name); }
      return { p, u };
    }
    const pQuadDown = prog(VS_QUAD, FS_DOWN);
    const pBlur = prog(VS_QUAD, FS_BLUR);
    const pComp = prog(VS_QUAD, FS_COMP);
    const pPts = prog(VS_PTS, FS_PTS);
    const pAsh = prog(VS_ASH, FS_ASH);

    // quad
    const quadVao = gl.createVertexArray(); gl.bindVertexArray(quadVao);
    const qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    for (const P of [pQuadDown, pBlur, pComp]) {
      const loc = gl.getAttribLocation(P.p, "a"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    }
    // points
    const ptsVao = gl.createVertexArray(); gl.bindVertexArray(ptsVao);
    const b1 = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b1); gl.bufferData(gl.ARRAY_BUFFER, rc, gl.STATIC_DRAW);
    let loc = gl.getAttribLocation(pPts.p, "a_rc"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    const b2 = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b2); gl.bufferData(gl.ARRAY_BUFFER, ign, gl.STATIC_DRAW);
    loc = gl.getAttribLocation(pPts.p, "a_ign"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 1, gl.FLOAT, false, 0, 0);
    // ash
    const ashVao = gl.createVertexArray(); gl.bindVertexArray(ashVao);
    const ashBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, ashBuf);
    const ashData = new Float32Array(MAXP * 4);
    gl.bufferData(gl.ARRAY_BUFFER, ashData.byteLength, gl.DYNAMIC_DRAW);
    loc = gl.getAttribLocation(pAsh.p, "a_p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 16, 0);
    loc = gl.getAttribLocation(pAsh.p, "a_l"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 1, gl.FLOAT, false, 16, 8);
    loc = gl.getAttribLocation(pAsh.p, "a_s"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 1, gl.FLOAT, false, 16, 12);
    gl.bindVertexArray(null);

    function target(w, h) {
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      if (floatOK) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fb, w, h };
    }
    function free(tg) { if (tg) { gl.deleteTexture(tg.tex); gl.deleteFramebuffer(tg.fb); } }
    let acc = null, s1 = null, s2 = null, W = 2, H = 2, DPR = 1;

    function resizeGL(w, h, dpr) {
      W = w; H = h; DPR = dpr;
      free(acc); free(s1); free(s2);
      acc = target(w, h);
      const bw = Math.max(1, w >> 2), bh = Math.max(1, h >> 2);
      s1 = target(bw, bh); s2 = target(bw, bh);
    }

    function draw(time) {
      if (!acc) return;
      const rr = rect();
      const P = progressAt(time);
      const dense = Math.min(1, time / T_FADE);
      const cellPx = rr[2] / n;
      const size = Math.max(1.6 * DPR, 0.9 * DPR + cellPx * 1.4);
      // 1. points into the accumulation target
      gl.bindFramebuffer(gl.FRAMEBUFFER, acc.fb); gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(pPts.p);
      gl.uniform4f(pPts.u.u_rect, rr[0], rr[1], rr[2], rr[3]);
      gl.uniform2f(pPts.u.u_res, W, H);
      gl.uniform1f(pPts.u.u_n, n); gl.uniform1f(pPts.u.u_time, time);
      gl.uniform1f(pPts.u.u_size, size); gl.uniform1f(pPts.u.u_hoverRow, hoverRow);
      gl.uniform1f(pPts.u.u_scale, ACC_SCALE);
      gl.bindVertexArray(ptsVao); gl.drawArrays(gl.POINTS, 0, nnz);
      gl.disable(gl.BLEND);
      // 2. downsample + blur
      gl.bindVertexArray(quadVao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, s1.fb); gl.viewport(0, 0, s1.w, s1.h);
      gl.useProgram(pQuadDown.p); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, acc.tex);
      gl.uniform1i(pQuadDown.u.u_tex, 0); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.useProgram(pBlur.p); gl.uniform1i(pBlur.u.u_tex, 0);
      for (let it = 0; it < 2; it++) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, s2.fb); gl.bindTexture(gl.TEXTURE_2D, s1.tex);
        gl.uniform2f(pBlur.u.u_dir, 1 / s1.w, 0); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, s1.fb); gl.bindTexture(gl.TEXTURE_2D, s2.tex);
        gl.uniform2f(pBlur.u.u_dir, 0, 1 / s1.h); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      // 3. composite
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
      gl.useProgram(pComp.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, acc.tex); gl.uniform1i(pComp.u.u_acc, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, s1.tex); gl.uniform1i(pComp.u.u_blur, 1);
      gl.uniform2f(pComp.u.u_res, W, H);
      gl.uniform4f(pComp.u.u_rect, rr[0], rr[1], rr[2], rr[3]);
      gl.uniform1f(pComp.u.u_P, Math.min(time, T0 + DUR + 0.5) <= T0 ? 0 : (time - T0) / DUR >= 1.3 ? 1.3 : (time <= T0 + DUR ? P : 1 + (time - T0 - DUR) / DUR));
      gl.uniform1f(pComp.u.u_time, Math.min(time, T_END));
      gl.uniform1f(pComp.u.u_dense, dense);
      gl.uniform1f(pComp.u.u_light, light() ? 1 : 0);
      gl.uniform1f(pComp.u.u_dpr, DPR);
      gl.uniform1f(pComp.u.u_hoverY, hoverRow < 0 ? -1 : (hoverRow + 0.5) / n);
      gl.uniform1f(pComp.u.u_scale, ACC_SCALE);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.activeTexture(gl.TEXTURE0);
      // 4. ash
      let m = 0;
      for (let i = 0; i < MAXP; i++) {
        if (ps.life[i] <= 0) continue;
        ashData[4 * m] = ps.x[i]; ashData[4 * m + 1] = ps.y[i];
        ashData[4 * m + 2] = ps.life[i] / ps.max[i]; ashData[4 * m + 3] = ps.size[i] * 2.2 * DPR; m++;
      }
      if (m) {
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(pAsh.p); gl.uniform2f(pAsh.u.u_res, W, H); gl.uniform1f(pAsh.u.u_light, light() ? 1 : 0);
        gl.bindVertexArray(ashVao); gl.bindBuffer(gl.ARRAY_BUFFER, ashBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, ashData.subarray(0, 4 * m));
        gl.drawArrays(gl.POINTS, 0, m);
        gl.disable(gl.BLEND);
      }
      gl.bindVertexArray(null);
    }
    return { resize: resizeGL, draw };
  }

  // =====================================================================
  // 2D fallback: the final frame and the dense state, no burn
  // =====================================================================
  function make2D() {
    const ctx = canvas.getContext("2d");
    let DPR = 1;
    return {
      resize(w, h, dpr) { DPR = dpr; },
      draw(time) {
        const rr = rect(); const L = light();
        ctx.fillStyle = L ? "#f3f3f0" : "#16110d"; ctx.fillRect(0, 0, canvas.width, canvas.height);
        const sz = Math.max(1.5 * DPR, rr[2] / n * 1.4);
        if (time < T0 + DUR * 0.5) {
          ctx.fillStyle = L ? "#cacac5" : "#3d3229";
          const step = 3 * DPR;
          for (let y = rr[1]; y < rr[1] + rr[3]; y += step) for (let x = rr[0]; x < rr[0] + rr[2]; x += step) ctx.fillRect(x, y, step / 2, step / 2);
          return;
        }
        ctx.fillStyle = L ? "rgba(214,51,26,0.85)" : "rgba(255,120,50,0.9)";
        for (let k = 0; k < nnz; k++) {
          const r = pairs[2 * k], c = pairs[2 * k + 1];
          ctx.fillRect(rr[0] + (c / n) * rr[2], rr[1] + (r / n) * rr[3], sz, sz);
        }
        if (hoverRow >= 0) {
          ctx.fillStyle = L ? "rgba(0,0,0,0.25)" : "rgba(255,240,220,0.3)";
          ctx.fillRect(rr[0], rr[1] + ((hoverRow + 0.5) / n) * rr[3], rr[2], DPR);
        }
      },
    };
  }
})();
