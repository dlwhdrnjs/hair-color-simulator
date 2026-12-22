'use strict';
/* 머리 염색 색상 시뮬레이터
 * 흐름: 사진 → 작업용 축소본 → (MediaPipe) 머리 마스크 → WebGL 셰이더가 OKLab 에서 색 변환
 * 사진은 어디로도 전송하지 않는다. 네트워크로 받는 것은 라이브러리와 모델 파일뿐이고,
 * 그 밖의 연결(MediaPipe 의 사용 통계 전송 포함)은 index.html 의 CSP 가 막는다. */

// ───────────── 설정 ─────────────
const MP_VERSION = '1.5.0';
const MP_CDNS = [
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`,
  `https://unpkg.com/@mediapipe/tasks-vision@${MP_VERSION}`,
];
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite';
const WORK_MAX = 1600;      // 작업용 이미지의 긴 변
const SEG_SIZE = 512;       // 모델 입력 크기
const L_MOVE = 0.74;        // 평균 명도를 목표 명도 쪽으로 옮기는 비율
const UNDO_MAX = 40;
const GRID_MAX = 9;

const PRESETS = [
  ['연한 애쉬 베이지', '#D5CBB0'], ['애쉬 베이지', '#C9BFA3'], ['밀크 베이지', '#E3D8BE'],
  ['연한 애쉬 블론드', '#DAD7C0'], ['실버 애쉬', '#C9C9C0'], ['로즈 샌드', '#D0C4A4'],
  ['샌드 골드', '#CDB36E'], ['크림 옐로우', '#EBDC8E'], ['올리브 샌드', '#BDB87A'],
  ['회갈 카키', '#A89F80'], ['허니 골드', '#D4A94F'], ['애쉬그레이', '#A9A9A4'], ['직접 고른 색', '#CFC6AE'],
].map(([name, hex]) => ({ name, hex }));
const CUSTOM = PRESETS.length - 1;

const $ = id => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

// ───────────── 상태 ─────────────
const S = {
  file: null, name: '', origW: 0, origH: 0, w: 0, h: 0,
  work: null,               // 작업용 2D 캔버스
  mask: null, autoMask: null, // Uint8Array(w*h)
  samples: null, stats: null,
  sel: 1, gridSet: new Set([0, 1, 2, 3, 4, 5, 6, 7, 8]),
  view: 'result', showMask: false, editing: false, brush: 'add', split: 0.5,
  zoom: 1, panX: 0, panY: 0, rootAuto: true, undo: [], redo: [],
};

// ───────────── 색 변환 (OKLab) ─────────────
const LIN = new Float32Array(256).map((_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
const oklab = (r8, g8, b8) => linOklab(LIN[r8], LIN[g8], LIN[b8]);
function linOklab(r, g, b) {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
const hexLab = h => oklab(parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16));

// ───────────── WebGL 렌더러 ─────────────
const VS = `#version 300 es
in vec2 p; uniform float uFlip; out vec2 uv;
void main(){ uv = p*.5+.5; gl_Position = vec4(p.x, p.y*uFlip, 0., 1.); }`;

const GLSL_LAB = `
vec3 toLab(vec3 c){
  c = mix(c/12.92, pow((c+.055)/1.055, vec3(2.4)), step(.04045, c));
  vec3 q = pow(vec3(dot(c,vec3(.4122214708,.5363325363,.0514459929)),
                    dot(c,vec3(.2119034982,.6806995451,.1073969566)),
                    dot(c,vec3(.0883024619,.2817188376,.6299787005))), vec3(1./3.));
  return vec3(dot(q,vec3(.2104542553,.7936177850,-.0040720468)),
              dot(q,vec3(1.9779984951,-2.4285922050,.4505937099)),
              dot(q,vec3(.0259040371,.7827717662,-.8086757660)));
}
vec3 toRgb(vec3 o){
  vec3 q = vec3(o.x+.3963377774*o.y+.2158037573*o.z, o.x-.1055613458*o.y-.0638541728*o.z, o.x-.0894841775*o.y-1.2914855480*o.z);
  q = q*q*q;
  vec3 c = vec3(dot(q,vec3(4.0767416621,-3.3077115913,.2309699292)),
                dot(q,vec3(-1.2684380046,2.6097574011,-.3413193965)),
                dot(q,vec3(-.0041960863,-.7034186147,1.7076147010)));
  c = clamp(c,0.,1.);
  return mix(c*12.92, 1.055*pow(c, vec3(1./2.4))-.055, step(.0031308, c));
}`;

const FS_BLUR = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D uTex; uniform vec2 uDir; uniform float uSigma;
void main(){
  vec4 s = texture(uTex, uv); float w = 1.; int r = int(ceil(uSigma*2.8));
  for(int i=1;i<=18;i++){ if(i>r) break;
    float k = exp(-.5*float(i*i)/(uSigma*uSigma));
    s += k*(texture(uTex, uv+uDir*float(i)) + texture(uTex, uv-uDir*float(i))); w += 2.*k; }
  o = s/w;
}`;

// 머리 영역만의 국소 평균 명도 (뿌리 판정용). r = L*마스크, g = 마스크
const FS_LOW = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D uImg, uMask; ${GLSL_LAB}
// 경계 픽셀은 피부·배경이 섞여 있으므로 안쪽 머리만 센다
void main(){ float m = smoothstep(.8, 1., texture(uMask, uv).r); o = vec4(toLab(texture(uImg, uv).rgb).x*m, m, 0., 1.); }`;

const FS_MAIN = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D uImg, uMask, uLow;
uniform vec4 uImgRect, uMaskRect;     // xy = 시작, zw = 크기
uniform vec2 uAB, uMeanAB;
uniform float uCurve, uMeanL, uTargetL, uStrength, uRootTh, uRootOn, uSplit, uOverlay;
${GLSL_LAB}
void main(){
  vec3 src = texture(uImg, uImgRect.xy + uv*uImgRect.zw).rgb;
  vec2 mv = uMaskRect.xy + uv*uMaskRect.zw;
  float m = texture(uMask, mv).r;
  if(uOverlay > .5){ o = vec4(mix(src, vec3(.93,.08,.12), m*.55), 1.); return; }
  if(m < .003 || uv.x < uSplit){ o = vec4(src,1.); return; }
  vec3 lab = toLab(src);

  // 뿌리 보존: 가닥 하나하나의 그림자가 아니라 주변까지 어두운 곳을 골라낸다
  vec2 lo = texture(uLow, mv).rg;
  float around = lo.g > .02 ? lo.r/lo.g : lab.x;
  float lit = smoothstep(uRootTh-.09, uRootTh+.09, mix(lab.x, around, .75));
  float keep = uRootOn > 1.5 ? 1.-lit : mix(1., mix(.15, 1., lit), uRootOn);   // 2 = 뿌리만 바꾸기(뿌리 탈색 예상)

  // 명도: 0 과 1 을 고정한 단조 곡선. 그림자는 어둡게, 하이라이트는 날아가지 않게 남는다
  // 많이 밝힐수록 평균보다 어두운 쪽을 더 눌러, 검은 머리도 납작한 회색이 되지 않게 한다
  float x = lab.x;
  if(x < uMeanL) x = uMeanL*pow(x/uMeanL, 1. + .28*clamp(log2(uCurve), 0., 2.6));
  float L = uCurve*x / (1. + (uCurve-1.)*x);
  // 색: 목표 a/b + 원본 변동 20%.
  // a/b 는 목표 명도에서의 값이라 어두운 곳에 그대로 쓰면 베이지가 국방색이 된다.
  // 명도에 비례해 채도를 줄이고, 그늘은 실제 금발처럼 색상을 갈색 쪽으로 조금 돌린다
  float k = clamp(L/uTargetL, 0., 1.), t = -.8*(1.-k);
  vec2 ab = mat2(cos(t), sin(t), -sin(t), cos(t)) * uAB * pow(k, .55) * (1. - .55*smoothstep(.9, 1., L));
  ab += .2*(lab.yz - uMeanAB);

  // 뿌리와 이어지는 구간에 원래 색기가 얼룩으로 남지 않게 색은 명도보다 조금 넓게 바꾼다
  o = vec4(toRgb(mix(lab, vec3(L, ab), m*uStrength*vec3(keep, vec2(sqrt(keep))))), 1.);
}`;

const canvas = $('view');
let R = null;   // 렌더러

function createRenderer() {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, premultipliedAlpha: false });
  if (!gl) return null;
  const program = fs => {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.bindAttribLocation(p, 0, 'p'); gl.linkProgram(p);
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  };
  const P = { blur: program(FS_BLUR), low: program(FS_LOW), main: program(FS_MAIN) };
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  const tex = (mip) => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    return t;
  };
  const target = (w, h, r8) => {
    const t = tex();
    gl.texImage2D(gl.TEXTURE_2D, 0, r8 ? gl.R8 : gl.RGBA8, w, h, 0, r8 ? gl.RED : gl.RGBA, gl.UNSIGNED_BYTE, null);
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { t, f, w, h };
  };
  const bind = (unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };
  const drawTo = (fb, w, h, prog, flip, y = 0) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.viewport(0, y, w, h);
    gl.uniform1f(prog.u.uFlip, flip); gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  const blur = (src, tmp, dst, sigma) => {
    const { p, u } = P.blur; gl.useProgram(p); gl.uniform1i(u.uTex, 0); gl.uniform1f(u.uSigma, sigma);
    bind(0, src); gl.uniform2f(u.uDir, 1 / tmp.w, 0); drawTo(tmp.f, tmp.w, tmp.h, P.blur, 1);
    bind(0, tmp.t); gl.uniform2f(u.uDir, 0, 1 / dst.h); drawTo(dst.f, dst.w, dst.h, P.blur, 1);
  };

  let img, raw, fA, fB, l0, l1, tile;
  return {
    gl, maxTex: gl.getParameter(gl.MAX_TEXTURE_SIZE),
    setImage(src, w, h) {
      for (const x of [fA, fB, l0, l1]) if (x) { gl.deleteTexture(x.t); gl.deleteFramebuffer(x.f); }
      gl.deleteTexture(img || null); gl.deleteTexture(raw || null);
      img = tex(true); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, src); gl.generateMipmap(gl.TEXTURE_2D);
      raw = tex(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, null);
      fA = target(w, h, true); fB = target(w, h, true);
      const lw = Math.max(1, w >> 2), lh = Math.max(1, h >> 2);
      l0 = target(lw, lh); l1 = target(lw, lh);
    },
    /** 바뀐 사각형만 GPU 로 올리고 페더링·국소 명도를 다시 계산 */
    setMask(mask, w, r, feather) {
      bind(0, raw);
      if (r && r.w > 0 && r.h > 0) {
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, w); gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, r.x); gl.pixelStorei(gl.UNPACK_SKIP_ROWS, r.y);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, r.x, r.y, r.w, r.h, gl.RED, gl.UNSIGNED_BYTE, mask);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0); gl.pixelStorei(gl.UNPACK_SKIP_PIXELS, 0); gl.pixelStorei(gl.UNPACK_SKIP_ROWS, 0);
      }
      blur(raw, fA, fB, feather);
      gl.useProgram(P.low.p); gl.uniform1i(P.low.u.uImg, 0); gl.uniform1i(P.low.u.uMask, 1);
      bind(1, fB.t); bind(0, img); drawTo(l0.f, l0.w, l0.h, P.low, 1);
      blur(l0.t, l1, l0, Math.max(1.2, Math.max(l0.w, l0.h) * 0.007));
    },
    /** 화면(기본 프레임버퍼)에 그린다. opt: {rect, imgRect, tileSrc, split, overlay} */
    draw(k, w, h, opt = {}) {
      // 썸네일(sub)은 캔버스를 다시 할당하지 않고 왼쪽 위 구석만 쓴다
      const sub = opt.sub && canvas.width >= w && canvas.height >= h;
      if (!sub && canvas.width !== w) canvas.width = w;
      if (!sub && canvas.height !== h) canvas.height = h;
      const { p, u } = P.main, rect = opt.rect || [0, 0, 1, 1];
      let t = img;
      if (opt.tileSrc) {
        tile = tile || tex(); t = tile; bind(0, tile);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, opt.tileSrc);
      }
      gl.useProgram(p); bind(2, l0.t); bind(1, fB.t); bind(0, t);
      gl.uniform1i(u.uImg, 0); gl.uniform1i(u.uMask, 1); gl.uniform1i(u.uLow, 2);
      gl.uniform4fv(u.uImgRect, opt.tileSrc ? [0, 0, 1, 1] : rect); gl.uniform4fv(u.uMaskRect, rect);
      gl.uniform2fv(u.uAB, k.ab); gl.uniform2fv(u.uMeanAB, k.meanAB);
      gl.uniform1f(u.uCurve, k.curve); gl.uniform1f(u.uMeanL, k.mean); gl.uniform1f(u.uTargetL, k.L); gl.uniform1f(u.uStrength, k.strength);
      gl.uniform1f(u.uRootTh, k.rootTh); gl.uniform1f(u.uRootOn, +k.rootOn);
      gl.uniform1f(u.uSplit, opt.split ?? 0); gl.uniform1f(u.uOverlay, opt.overlay ? 1 : 0);
      drawTo(null, w, h, P.main, -1, canvas.height - h);
    },
    freeTile() { if (tile) { gl.deleteTexture(tile); tile = null; } },
  };
}

// ───────────── 통계와 색 파라미터 ─────────────
function buildSamples() {
  const { w, h } = S, d = S.work.getContext('2d').getImageData(0, 0, w, h).data;
  const step = Math.max(1, Math.round(Math.sqrt(w * h / 60000)));
  const n = Math.ceil(w / step) * Math.ceil(h / step);
  const idx = new Uint32Array(n), lab = new Float32Array(n * 3), cie = new Float32Array(n * 3);
  let k = 0;
  for (let y = 0; y < h; y += step) for (let x = 0; x < w; x += step) {
    const i = y * w + x; idx[k] = i; lab.set(oklab(d[i * 4], d[i * 4 + 1], d[i * 4 + 2]), k * 3);
    const c = AdvisorEngine.linToLab(LIN[d[i * 4]], LIN[d[i * 4 + 1]], LIN[d[i * 4 + 2]]); cie[k * 3] = c.L; cie[k * 3 + 1] = c.a; cie[k * 3 + 2] = c.b; k++;
  }
  S.samples = { idx, lab, cie, step };
}

/** 머리 픽셀의 명도 히스토그램(100칸, 칸마다 a/b 합)과 경계 상자 */
function computeStats() {
  const { idx, lab } = S.samples, n = new Float64Array(100), a = new Float64Array(100), b = new Float64Array(100), l = new Float64Array(100);
  let total = 0, x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
  for (let k = 0; k < idx.length; k++) {
    if (S.mask[idx[k]] < 128) continue;
    const L = lab[k * 3], q = clamp(L * 100 | 0, 0, 99);
    n[q]++; l[q] += L; a[q] += lab[k * 3 + 1]; b[q] += lab[k * 3 + 2]; total++;
    const x = idx[k] % S.w, y = idx[k] / S.w | 0;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  S.stats = { n, l, a, b, total, box: total ? [x0, y0, x1, y1] : null };
  // 자동 분할이 있으면 그때 한 번만 정한다. 붓질로 피부가 섞일 때 기준이 튀지 않게
  if (S.rootAuto && total && !S.rootSet) { S.rootSet = !!S.autoMask; setSlider('rootTh', autoRoot()); }
  window.Advisor?.measure();
}

/** 뿌리와 탈색모처럼 명도가 둘로 갈리면 그 사이를, 아니면 가장 어두운 10% 정도를 기준으로 삼는다 */
function autoRoot() {
  const { n, l, total } = S.stats; if (!total) return 20;
  let cum = 0, p10 = 0, best = 0, cut = 0, w0 = 0, s0 = 0, m0 = 0, m1 = 0;
  const sum = l.reduce((x, y) => x + y, 0);
  for (let i = 0; i < 100; i++) {
    cum += n[i]; if (cum < total * 0.1) p10 = i + 1;
    w0 += n[i]; s0 += l[i]; const w1 = total - w0; if (!w0 || !w1) continue;
    const u0 = s0 / w0, u1 = (sum - s0) / w1, v = w0 * w1 * (u0 - u1) ** 2;
    if (v > best) { best = v; cut = i; m0 = u0; m1 = u1; }
  }
  return S.autoMask && m0 < 0.42 && m1 > 0.58 ? clamp(cut - 8, 5, 45) : clamp(p10, 5, 60);
}

const val = id => +$(id).value;

/** 실제로 색이 바뀔 머리의 평균(OKLab). rootOn: false 전체, true 뿌리 제외, 2 뿌리만 */
function hairMean(rootOn, th) {
  const st = S.stats; let W = 0, L = 0, A = 0, B = 0;
  if (st) for (let i = 0; i < 100; i++) if (st.n[i]) {
    const lit = smooth(th - 0.09, th + 0.09, (i + 0.5) / 100), k = rootOn === 2 ? 1 - lit : rootOn ? 0.05 + 0.95 * lit : 1;
    W += k * st.n[i]; L += k * st.l[i]; A += k * st.a[i]; B += k * st.b[i];
  }
  return { mean: W ? clamp(L / W, 0.08, 0.95) : 0.5, meanAB: W ? [A / W, B / W] : [0, 0] };
}
const curveFor = (mean, goal) => goal * (1 - mean) / (mean * (1 - goal));

/** 추천 엔진의 제품별 예상 변화. 머리 평균색을 OKLab 차이만큼 옮기거나(기본), 뿌리만 정해진 색으로 옮긴다(rootOn = 2) */
function shiftParams(from, to, rootOn, rootTh) {
  const { mean, meanAB } = hairMean(rootOn, rootTh), only = rootOn === 2;
  const L = clamp(only ? to[0] : mean + to[0] - from[0], 0.08, 0.95), ab = [1, 2].map(i => only ? to[i] : meanAB[i - 1] + to[i] - from[i]);
  return { L, mean, curve: curveFor(mean, L), ab, meanAB, strength: 1, rootOn, rootTh };
}

function colorParams(hex) {
  const t = hexLab(hex), rootOn = $('rootOn').checked, th = val('rootTh') / 100, { mean, meanAB } = hairMean(rootOn, th);
  const goal = clamp(mean + L_MOVE * (t[0] - mean) + val('bright') / 100 * 0.6, 0.08, 0.93);
  const y = val('yellow') * 0.0015, g = val('green') * 0.0013;
  return {
    L: t[0], mean, curve: curveFor(mean, goal),
    ab: [t[1] - 0.26 * y - 0.9 * g, t[2] + 0.97 * y + 0.42 * g],
    meanAB,
    strength: val('strength') / 100, rootOn, rootTh: th,
  };
}

// ───────────── 화면 그리기 ─────────────
let queued = false, dirty = null, maskDirty = false, statsDirty = false, gridDirty = true;
function invalidate() { gridDirty = true; if (!queued) { queued = true; requestAnimationFrame(render); } }
function touchMask(r) {
  if (r) dirty = dirty ? union(dirty, r) : r;
  maskDirty = statsDirty = true; invalidate();
}
const union = (a, b) => { const x = Math.min(a.x, b.x), y = Math.min(a.y, b.y); return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y }; };
const fullRect = () => ({ x: 0, y: 0, w: S.w, h: S.h });

function render() {
  queued = false;
  if (!R || !S.mask || document.hidden || R.gl.isContextLost()) return;
  if (maskDirty) { R.setMask(S.mask, S.w, dirty, val('feather')); dirty = null; maskDirty = false; }
  if (statsDirty && !stroke) { statsDirty = false; computeStats(); }   // 붓질 중에는 색이 흔들리지 않게 끝난 뒤에 갱신
  window.Advisor?.draw();
  if (S.view === 'grid') { if (gridDirty) renderGrid(); gridDirty = false; return; }
  R.draw(colorParams(PRESETS[S.sel].hex), S.w, S.h, {
    overlay: S.showMask && !holding, split: holding ? 2 : S.view === 'compare' ? S.split : 0,
  });
}

const narrow = matchMedia('(max-width:820px)');
/** 머리 주변을 4:5(좁은 화면은 정사각)로 잘라 같은 구도로 비교 */
function gridCrop() {
  const asp = narrow.matches ? 1 : 0.8, b = S.stats?.box || [0, 0, S.w, S.h];
  let h = Math.max((b[3] - b[1]) * 1.3, (b[2] - b[0]) * 1.3 / asp, S.h * 0.2), w = h * asp;
  const f = Math.min(1, S.w / w, S.h / h); w *= f; h *= f;
  const x = clamp((b[0] + b[2]) / 2 - w / 2, 0, S.w - w), y = clamp((b[1] + b[3]) / 2 - h / 2, 0, S.h - h);
  return { rect: [x / S.w, y / S.h, w / S.w, h / S.h], ratio: h / w };
}
function buildGrid() {
  $('grid').replaceChildren(...[...S.gridSet].sort((a, b) => a - b).map(i => {
    const b = document.createElement('button'), c = document.createElement('canvas'), d = document.createElement('div'), sw = document.createElement('i');
    b.type = 'button'; b.dataset.i = i; b.setAttribute('aria-pressed', i === S.sel);
    sw.style.background = PRESETS[i].hex; d.append(sw, PRESETS[i].name); b.append(c, d);
    b.onclick = () => { S.sel = i; setView('result'); syncPalette(); };
    return b;
  }));
}
function renderGrid() {
  const cells = $('grid').children; if (!cells.length) return;
  const { rect, ratio } = gridCrop();
  const w = clamp(Math.round(cells[0].clientWidth * Math.min(2, devicePixelRatio || 1)), 80, 700), h = Math.round(w * ratio);
  for (const cell of cells) {
    const c = cell.firstChild; if (c.width !== w) c.width = w; if (c.height !== h) c.height = h;
    R.draw(colorParams(PRESETS[cell.dataset.i].hex), w, h, { rect, sub: true });
    c.getContext('2d').drawImage(canvas, 0, 0, w, h, 0, 0, w, h);
  }
}

function layout() {
  if (!S.work) return;
  const st = $('stage'), W = st.clientWidth, H = st.clientHeight, f = Math.min(W / S.w, H / S.h);
  const w = S.w * f * S.zoom, h = S.h * f * S.zoom;
  // 화면보다 크면 가장자리 안쪽으로 제한, 작으면 가운데
  S.panX = w > W ? clamp(S.panX, (W - w) / 2, (w - W) / 2) : 0;
  S.panY = h > H ? clamp(S.panY, (H - h) / 2, (h - H) / 2) : 0;
  Object.assign($('wrap').style, { width: w + 'px', height: h + 'px', left: (W - w) / 2 + S.panX + 'px', top: (H - h) / 2 + S.panY + 'px' });
  $('split').style.left = S.split * 100 + '%';
  $('split').setAttribute('aria-valuenow', Math.round(S.split * 100));
  const z = $('btnZoom'), zoomed = S.zoom > 1.05; z.textContent = zoomed ? '전체 보기' : '머리 확대';
  z.hidden = S.view === 'grid' || !(zoomed || hairZoom() > 1.15);
}
/** 머리와 얼굴이 화면을 채우는 배율. 작업 이미지보다 지나치게 키워 흐려지지는 않게 한다 */
function hairZoom() {
  const b = S.stats?.box; if (!b) return 1;
  const st = $('stage'), f = Math.min(st.clientWidth / S.w, st.clientHeight / S.h);
  return clamp(Math.min(st.clientHeight / ((b[3] - b[1]) * 2), st.clientWidth / ((b[2] - b[0]) * 1.5)) / f, 1, Math.max(1, Math.min(5, 1.5 / f)));
}
function focusHair() {
  const b = S.stats?.box, z = hairZoom(); if (!b || z < 1.15) return;
  const st = $('stage'), k = Math.min(st.clientWidth / S.w, st.clientHeight / S.h) * z;
  S.zoom = z; S.panX = (S.w / 2 - (b[0] + b[2]) / 2) * k; S.panY = (S.h / 2 - b[1] - (b[3] - b[1]) * 0.85) * k; layout();
}
function zoomAt(cx, cy, z) {
  const r = $('wrap').getBoundingClientRect(), s = $('stage').getBoundingClientRect(), next = clamp(z, 1, 8), k = next / S.zoom;
  S.panX = cx - (cx - (r.left + r.width / 2)) * k - (s.left + s.width / 2);
  S.panY = cy - (cy - (r.top + r.height / 2)) * k - (s.top + s.height / 2);
  S.zoom = next; layout();
}

// ───────────── 머리 분할 ─────────────
let segmenter = null;
function loadSegmenter() {
  if (!segmenter) {
    segmenter = (async () => {
      let err;
      for (const base of MP_CDNS) {
        try {
          const { FilesetResolver, ImageSegmenter } = await import(`${base}/vision_bundle.mjs`);
          const files = await FilesetResolver.forVisionTasks(`${base}/wasm`);
          const seg = await ImageSegmenter.createFromOptions(files, {
            baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
            runningMode: 'IMAGE', outputConfidenceMasks: true, outputCategoryMask: false,
          });
          seg.segment(newCanvas(SEG_SIZE, SEG_SIZE)).close();   // 첫 추론이 느리므로 사진을 고르기 전에 미리 한 번
          return seg;
        } catch (e) { err = e; console.warn('분할 모델 로드 실패:', base, e); }
      }
      throw err;
    })();
    segmenter.catch(() => { segmenter = null; });   // 다음 사진에서 다시 시도
  }
  return segmenter;
}

const newCanvas = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; };

/** 작업 이미지의 정사각 영역을 모델에 넣고 확률 맵(SEG_SIZE²)을 얻는다 */
function segmentSquare(seg, x, y, side) {
  const c = newCanvas(SEG_SIZE, SEG_SIZE), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.fillStyle = '#808080'; g.fillRect(0, 0, SEG_SIZE, SEG_SIZE);
  const k = SEG_SIZE / side; g.drawImage(S.work, -x * k, -y * k, S.w * k, S.h * k);
  const res = seg.segment(c), m = res.confidenceMasks[res.confidenceMasks.length - 1];
  const out = { p: Float32Array.from(m.getAsFloat32Array()), w: m.width, h: m.height };
  res.close();
  return out;
}

/** 가장 큰 덩어리에 비해 아주 작은 조각(배경 오검출)을 지운다 */
function dropSpecks({ p, w, h }) {
  const id = new Int32Array(w * h), area = [0], q = new Int32Array(w * h);
  for (let s = 0; s < p.length; s++) {
    if (id[s] || p[s] < 0.3) continue;
    const c = area.length; let head = 0, tail = 0; q[tail++] = s; id[s] = c;
    while (head < tail) {
      const i = q[head++], x = i % w;
      for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
        if (j >= 0 && j < p.length && !id[j] && p[j] >= 0.3) { id[j] = c; q[tail++] = j; }
    }
    area.push(tail);
  }
  const min = area.reduce((a, b) => Math.max(a, b), 0) * 0.06;
  for (let i = 0; i < p.length; i++) if (id[i] && area[id[i]] < min) p[i] = 0;
}

function boxBlur(src, w, h, r) {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let y = 0; y < h; y++) {
    let s = 0; const o = y * w;
    for (let x = -r; x < w; x++) { if (x + r < w) s += src[o + x + r]; if (x - r - 1 >= 0) s -= src[o + x - r - 1]; if (x >= 0) tmp[o + x] = s / (Math.min(w - 1, x + r) - Math.max(0, x - r) + 1); }
  }
  const col = new Float64Array(w);
  for (let y = -r; y < h; y++) {
    const a = y + r < h ? (y + r) * w : -1, b = y - r - 1 >= 0 ? (y - r - 1) * w : -1, n = Math.min(h - 1, y + r) - Math.max(0, y - r) + 1;
    for (let x = 0; x < w; x++) { if (a >= 0) col[x] += tmp[a + x]; if (b >= 0) col[x] -= tmp[b + x]; if (y >= 0) out[y * w + x] = col[x] / n; }
  }
  return out;
}

/** 가이드 필터: 저해상도 마스크 경계를 실제 머리카락 경계(밝기 차이)에 맞춘다.
 * 머리가 있는 사각형(box)만, 계수는 절반 해상도에서 구해 원래 크기로 보간한다 */
function refine(prob, box) {
  const out = new Uint8Array(S.w * S.h), { x: bx, y: by, w, h } = box;
  const d = S.work.getContext('2d').getImageData(bx, by, w, h).data, I = new Float32Array(w * h);
  for (let i = 0; i < I.length; i++) I[i] = (0.3 * d[i * 4] + 0.59 * d[i * 4 + 1] + 0.11 * d[i * 4 + 2]) / 255;
  const sw = Math.ceil(w / 2), sh = Math.ceil(h / 2), n = sw * sh, i0 = new Float32Array(n), p0 = new Float32Array(n), II = new Float32Array(n), Ip = new Float32Array(n);
  for (let y = 0, k = 0; y < sh; y++) for (let x = 0; x < sw; x++, k++) {
    const a = y * 2 * w + x * 2, r = x * 2 + 1 < w ? 1 : 0, b = y * 2 + 1 < h ? w : 0;
    const v = (I[a] + I[a + r] + I[a + b] + I[a + b + r]) / 4, p = (prob[a] + prob[a + r] + prob[a + b] + prob[a + b + r]) / 4;
    i0[k] = v; p0[k] = p; II[k] = v * v; Ip[k] = v * p;
  }
  const r = Math.max(1, Math.round(Math.max(S.w, S.h) / 440)), eps = 0.0012, bl = m => boxBlur(m, sw, sh, r);
  const mI = bl(i0), mp = bl(p0), mII = bl(II), mIp = bl(Ip);
  for (let i = 0; i < n; i++) { const a = (mIp[i] - mI[i] * mp[i]) / (mII[i] - mI[i] * mI[i] + eps); mIp[i] = a; mII[i] = mp[i] - a * mI[i]; }
  const A = bl(mIp), B = bl(mII);
  for (let y = 0; y < h; y++) {
    const fy = clamp(y / 2 - 0.25, 0, sh - 1), y0 = fy | 0, ty = fy - y0, r0 = y0 * sw, r1 = Math.min(sh - 1, y0 + 1) * sw;
    for (let x = 0; x < w; x++) {
      const fx = clamp(x / 2 - 0.25, 0, sw - 1), x0 = fx | 0, tx = fx - x0, x1 = Math.min(sw - 1, x0 + 1);
      const mixAt = m => (m[r0 + x0] * (1 - tx) + m[r0 + x1] * tx) * (1 - ty) + (m[r1 + x0] * (1 - tx) + m[r1 + x1] * tx) * ty;
      out[(by + y) * S.w + bx + x] = 255 * smooth(0.22, 0.82, mixAt(A) * I[y * w + x] + mixAt(B));
    }
  }
  return out;
}

async function autoSegment() {
  const seg = await loadSegmenter(), { w, h } = S;
  const side = Math.max(w, h), full = segmentSquare(seg, (w - side) / 2, (h - side) / 2, side);
  dropSpecks(full);
  const paint = newCanvas(w, h), g = paint.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high';
  const put = (m, x, y, s) => {
    const c = newCanvas(m.w, m.h), im = new ImageData(m.w, m.h);
    for (let i = 0; i < m.p.length; i++) { im.data[i * 4] = m.p[i] * 255; im.data[i * 4 + 3] = 255; }
    c.getContext('2d').putImageData(im, 0, 0); g.drawImage(c, x, y, s, s);
  };
  let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
  full.p.forEach((v, i) => { if (v > 0.4) { const x = i % full.w, y = i / full.w | 0; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } });
  if (x1 < 0) return new Uint8Array(w * h);
  const k = side / full.w, ox = (w - side) / 2, oy = (h - side) / 2;
  const cs = Math.max(x1 - x0, y1 - y0) * k * 1.5;
  if (cs < side * 0.85) {
    // 머리 주변만 잘라 한 번 더 분할해 경계 해상도를 높인다
    let cx = (x0 + x1) / 2 * k + ox - cs / 2, cy = (y0 + y1) / 2 * k + oy - cs / 2;
    if (cs <= w) cx = clamp(cx, 0, w - cs); if (cs <= h) cy = clamp(cy, 0, h - cs);
    const near = segmentSquare(seg, cx, cy, cs); dropSpecks(near); put(near, cx, cy, cs);
  } else put(full, ox, oy, side);
  const m = Math.round(side * 0.04) + 8, X = clamp(Math.floor(x0 * k + ox) - m, 0, w - 1), Y = clamp(Math.floor(y0 * k + oy) - m, 0, h - 1);
  const box = { x: X, y: Y, w: clamp(Math.ceil((x1 + 1) * k + ox) + m, X + 1, w) - X, h: clamp(Math.ceil((y1 + 1) * k + oy) + m, Y + 1, h) - Y };
  const px = g.getImageData(box.x, box.y, box.w, box.h).data, prob = new Float32Array(box.w * box.h);
  for (let i = 0; i < prob.length; i++) prob[i] = px[i * 4] / 255;
  return refine(prob, box);
}

// ───────────── 사진 열기 ─────────────
async function decode(file) {
  try { return await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch { /* 아래로 */ }
  const url = URL.createObjectURL(file);
  try { const im = new Image(); im.src = url; await im.decode(); return im; } finally { setTimeout(() => URL.revokeObjectURL(url), 1000); }
}
const dims = im => [im.naturalWidth || im.width, im.naturalHeight || im.height];
const busy = t => { $('busy').hidden = !t; $('busyText').textContent = t || ''; };
let statusTimer = 0;
const status = (t, warn) => {
  const s = $('status'); s.textContent = t; s.classList.toggle('warn', !!warn); s.classList.toggle('show', !!t);
  clearTimeout(statusTimer); if (t) statusTimer = setTimeout(() => s.classList.remove('show'), warn ? 9000 : 4500);
};
const nextFrame = () => new Promise(r => setTimeout(r, 30));

let loadId = 0;
async function openFile(file) {
  if (!file) return;
  if (!R) return status('이 브라우저는 WebGL2 를 지원하지 않아 실행할 수 없어요. 최신 Chrome, Safari, Edge, Firefox 에서 열어주세요.', true);
  const id = ++loadId; busy('사진을 여는 중'); status('');
  let im;
  try { im = await decode(file); } catch {
    if (id !== loadId) return;
    busy(); return status('이 파일은 열 수 없어요. JPG, PNG, WebP 사진을 선택해주세요. (HEIC 는 Safari 에서만 열립니다)', true);
  }
  if (id !== loadId) return;
  const [ow, oh] = dims(im), f = Math.min(1, WORK_MAX / Math.max(ow, oh)), w = Math.max(1, Math.round(ow * f)), h = Math.max(1, Math.round(oh * f));
  const work = newCanvas(w, h), g = work.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high'; g.fillStyle = '#fff'; g.fillRect(0, 0, w, h); g.drawImage(im, 0, 0, w, h); im.close?.();
  setTab('color'); S.showMask = false;
  Object.assign(S, { file, origW: ow, origH: oh, w, h, work, mask: new Uint8Array(w * h), autoMask: null, stats: null, undo: [], redo: [], zoom: 1, panX: 0, panY: 0, rootAuto: true, rootSet: false });
  window.Advisor?.newPhoto(); stroke = null; syncUndo();
  R.setImage(work, w, h); buildSamples();
  $('drop').hidden = true; $('viewbar').hidden = $('btnReplace').hidden = false; $('controls').inert = false;
  $('brush').value = clamp(Math.round(Math.max(w, h) / 30), 8, 120); syncSlider('brush');
  setView(S.view === 'grid' ? 'result' : S.view); touchMask(fullRect());

  busy('머리 영역을 찾는 중'); await nextFrame();
  const slow = setTimeout(() => id === loadId && busy('처음 한 번은 파일을 받느라 조금 걸려요'), 4000);
  try {
    const m = await autoSegment();
    if (id !== loadId) return;
    S.mask = m; S.autoMask = m.slice(); S.rootSet = false; touchMask(fullRect()); render();
    if (S.stats.total) focusHair();
    if (S.stats.total) status('머리를 찾았어요. 사진을 길게 누르면 원본이 보여요.');
    else { setTab('mask'); status('사진에서 머리를 찾지 못했어요. 브러시로 머리 부분을 칠해주세요.', true); }
  } catch (e) {
    if (id !== loadId) return;
    console.error(e); setTab('mask');
    status('자동 분할 모델을 불러오지 못했어요. 브러시로 머리 부분을 칠하면 그대로 쓸 수 있습니다.', true);
  }
  clearTimeout(slow); $('btnMaskAuto').disabled = !S.autoMask;
  busy();
}

// ───────────── 브러시 ─────────────
let stroke = null;
const pointers = new Map(); let pinch = null, pan = null;
const toImage = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * S.w, (e.clientY - r.top) / r.height * S.h]; };
/** 브러시 크기는 화면 px 기준. 확대하면 더 세밀해진다 */
const brushRadius = () => val('brush') / 2 * S.w / canvas.getBoundingClientRect().width;

function dab(x, y, r) {
  const { w, h, mask } = S, x0 = clamp(Math.floor(x - r), 0, w), x1 = clamp(Math.ceil(x + r) + 1, 0, w), y0 = clamp(Math.floor(y - r), 0, h), y1 = clamp(Math.ceil(y + r) + 1, 0, h);
  const add = S.brush === 'add', edge = Math.max(1, r * 0.2);
  for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) {
    const v = clamp((r - Math.hypot(i - x, j - y)) / edge, 0, 1) * 255; if (!v) continue;
    const k = j * w + i; mask[k] = add ? Math.max(mask[k], v) : Math.min(mask[k], 255 - v);
  }
  return { x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0) };
}
function strokeTo(x, y) {
  const r = brushRadius(), dx = x - stroke.x, dy = y - stroke.y, n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / Math.max(1, r * 0.3)));
  for (let i = 1; i <= n; i++) {
    const d = dab(stroke.x + dx * i / n, stroke.y + dy * i / n, r);
    if (d.w && d.h) { stroke.rect = stroke.rect ? union(stroke.rect, d) : d; touchMask(d); }
  }
  stroke.x = x; stroke.y = y;
}
function pushUndo(before, r) {
  if (!r) return;
  const data = new Uint8Array(r.w * r.h);
  for (let j = 0; j < r.h; j++) { const o = (r.y + j) * S.w + r.x; data.set(before.subarray(o, o + r.w), j * r.w); }
  S.undo.push({ r, data }); if (S.undo.length > UNDO_MAX) S.undo.shift();
  S.redo = []; syncUndo();
}
const syncUndo = () => { $('btnUndo').disabled = !S.undo.length; $('btnRedo').disabled = !S.redo.length; };
/** from 의 마지막 조각을 마스크와 맞바꾸고 to 에 넣는다 */
function swapMask(from, to) {
  if (stroke) return; const u = from.pop(); if (!u) return;
  const { r } = u, now = new Uint8Array(r.w * r.h);
  for (let j = 0; j < r.h; j++) { const o = (r.y + j) * S.w + r.x; now.set(S.mask.subarray(o, o + r.w), j * r.w); S.mask.set(u.data.subarray(j * r.w, (j + 1) * r.w), o); }
  to.push({ r, data: now }); syncUndo(); touchMask(r);
}
const undo = () => swapMask(S.undo, S.redo), redo = () => swapMask(S.redo, S.undo);
function endStroke(cancel) {
  if (!stroke) return; const s = stroke; stroke = null;
  if (cancel) { S.mask.set(s.before); touchMask(s.rect); } else { pushUndo(s.before, s.rect); touchMask(null); }
}
function replaceMask(m) { pushUndo(S.mask, fullRect()); S.mask = m; touchMask(fullRect()); }

function moveRing(e) {
  const ring = $('ring'), on = S.editing && e && e.type !== 'pointerleave' && S.view !== 'grid';
  ring.hidden = !on; if (!on) return;
  const s = $('stage').getBoundingClientRect(), d = val('brush');
  Object.assign(ring.style, { width: d + 'px', height: d + 'px', transform: `translate(${e.clientX - s.left - d / 2}px,${e.clientY - s.top - d / 2}px)` });
}

// 결과 화면을 누르고 있는 동안 원본을 보여준다
let holding = false, holdTimer = 0, holdAt = null;
function setHold(on) { clearTimeout(holdTimer); if (holding === on) return; holding = on; $('tagL').hidden = !on; invalidate(); }

const wrap = $('wrap');
wrap.addEventListener('pointerdown', e => {
  if (e.target.closest('#split')) return;
  e.preventDefault(); wrap.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 2) {
    setHold(false); endStroke(true); pan = null; const [a, b] = [...pointers.values()];
    pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, z: S.zoom, c: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] };
  } else if (pointers.size === 1) {
    if (S.editing && e.button === 0) {
      const [x, y] = toImage(e); stroke = { x, y, rect: null, before: S.mask.slice() }; strokeTo(x, y); moveRing(e);
    } else {
      pan = [e.clientX, e.clientY];
      if (S.view === 'result' && e.button === 0) { holdAt = pan; holdTimer = setTimeout(() => setHold(true), 180); }
    }
  }
});
wrap.addEventListener('pointermove', e => {
  moveRing(e); if (!pointers.has(e.pointerId)) return; pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pinch && pointers.size === 2) {
    const [a, b] = [...pointers.values()], c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    S.panX += c[0] - pinch.c[0]; S.panY += c[1] - pinch.c[1]; pinch.c = c; layout();
    zoomAt(c[0], c[1], pinch.z * Math.hypot(a[0] - b[0], a[1] - b[1]) / pinch.d);
  } else if (stroke) for (const q of e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]) strokeTo(...toImage(q));
  else if (pan) { if (!holding && Math.hypot(e.clientX - holdAt?.[0], e.clientY - holdAt?.[1]) > 8) clearTimeout(holdTimer); S.panX += e.clientX - pan[0]; S.panY += e.clientY - pan[1]; pan = [e.clientX, e.clientY]; layout(); }
});
const up = e => { setHold(false); if (!pointers.delete(e.pointerId)) return; if (pointers.size < 2) pinch = null; if (!pointers.size) { endStroke(e.type === 'pointercancel'); pan = null; } if (e.pointerType === 'touch') moveRing(null); };
wrap.addEventListener('pointerup', up); wrap.addEventListener('pointercancel', up); wrap.addEventListener('pointerleave', moveRing);
wrap.addEventListener('contextmenu', e => e.preventDefault());
$('stage').addEventListener('wheel', e => {
  if (!S.work || S.view === 'grid') return; e.preventDefault(); zoomAt(e.clientX, e.clientY, S.zoom * Math.exp(-e.deltaY * 0.0016)); moveRing(e);
}, { passive: false });

const split = $('split');
const setSplit = v => { S.split = clamp(v, 0, 1); layout(); invalidate(); };
split.addEventListener('pointerdown', e => { e.preventDefault(); split.focus({ preventScroll: true }); split.setPointerCapture(e.pointerId); });
split.addEventListener('pointermove', e => { if (split.hasPointerCapture(e.pointerId)) setSplit(toImage(e)[0] / S.w); });
split.addEventListener('keydown', e => { const d = { ArrowLeft: -0.02, ArrowRight: 0.02 }[e.key]; if (d) { e.preventDefault(); setSplit(S.split + d); } });

// ───────────── 내보내기 (원본 해상도) ─────────────
/** 모바일 브라우저의 캔버스 한도를 넘으면 조용히 빈 그림이 되므로 끝 픽셀을 찍어 확인한다 */
function bigCanvas(w, h) {
  try {
    const c = newCanvas(w, h), g = c.getContext('2d'); g.fillStyle = '#f00'; g.fillRect(w - 1, h - 1, 1, 1);
    if (g.getImageData(w - 1, h - 1, 1, 1).data[0] === 255) return c; c.width = c.height = 0;
  } catch { /* 한도 초과 */ }
  return null;
}
function download(file) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(file); a.download = file.name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
/** 휴대폰은 다운로드가 파일 앱으로 들어가 찾기 어려우므로, 사진첩에 넣을 수 있는 공유 창을 먼저 권한다 */
function deliver(file) {
  if (!matchMedia('(pointer:coarse)').matches || !navigator.canShare?.({ files: [file] })) return download(file);
  const url = URL.createObjectURL(file), d = $('saveDlg'); $('saveImg').src = url;
  $('btnShare').onclick = () => navigator.share({ files: [file] }).then(() => d.close(), e => { if (e.name !== 'AbortError') { download(file); d.close(); } });
  $('btnFile').onclick = () => { download(file); d.close(); };
  d.onclose = () => { $('saveImg').removeAttribute('src'); URL.revokeObjectURL(url); };
  d.showModal();
}
async function exportImage(compare) {
  busy('저장할 이미지를 만드는 중'); await nextFrame();
  try {
    const src = await decode(S.file), cols = compare ? 2 : 1;
    let k = 1, out; const size = () => [Math.max(1, Math.round(S.origW * k)), Math.max(1, Math.round(S.origH * k))];
    while (!(out = bigCanvas(size()[0] * cols, size()[1])) && k > 0.1) k *= 0.85;
    if (!out) throw new Error('canvas limit');
    const [W, H] = size(), g = out.getContext('2d'), T = Math.min(2048, R.maxTex), p = colorParams(PRESETS[S.sel].hex), off = (cols - 1) * W;
    g.imageSmoothingQuality = 'high'; g.fillStyle = '#fff'; g.fillRect(0, 0, out.width, H);
    if (compare) g.drawImage(src, 0, 0, W, H);
    const t = newCanvas(1, 1), tg = t.getContext('2d');
    for (let y = 0; y < H; y += T) for (let x = 0; x < W; x += T) {
      const tw = Math.min(T, W - x), th = Math.min(T, H - y); t.width = tw; t.height = th;
      tg.imageSmoothingQuality = 'high'; tg.fillStyle = '#fff'; tg.fillRect(0, 0, tw, th); tg.drawImage(src, -x, -y, W, H);
      R.draw(p, tw, th, { tileSrc: t, rect: [x / W, y / H, tw / W, th / H] });
      g.drawImage(canvas, off + x, y);
    }
    src.close?.(); R.freeTile(); render();
    const blob = await new Promise(r => out.toBlob(r, 'image/png')); out.width = out.height = 0;
    if (!blob) throw new Error('toBlob');
    deliver(new File([blob], `염색_${PRESETS[S.sel].name.replace(/\s/g, '')}${compare ? '_비교' : ''}.png`, { type: 'image/png' }));
    status(k < 1 ? `이 기기의 이미지 크기 한도 때문에 ${W}×${H}로 줄여 저장했어요.` : `${W * cols}×${H} PNG로 만들었어요.`, k < 1);
  } catch (e) { console.error(e); render(); status('이미지를 저장하지 못했어요. 다른 탭을 닫고 다시 시도해주세요.', true); }
  busy();
}

// ───────────── UI ─────────────
const setPressed = (sel, on) => document.querySelectorAll(sel).forEach(b => b.setAttribute('aria-pressed', on(b)));
function setView(v) {
  S.view = v; if (v !== 'result') { S.showMask = false; if (S.editing) setTab('color'); }
  setPressed('[data-view]', b => b.dataset.view === v); $('btnMask').setAttribute('aria-pressed', S.showMask);
  $('stage').classList.toggle('is-grid', v === 'grid');
  $('wrap').hidden = v === 'grid'; $('grid').hidden = $('gridHint').hidden = v !== 'grid'; $('btnMask').hidden = v === 'grid';
  $('split').hidden = $('tagL').hidden = $('tagR').hidden = v !== 'compare';
  if (v === 'grid') buildGrid(); syncPalette(); layout(); invalidate();
}
function setEditing(on) {
  if (on && S.view !== 'result') setView('result');
  S.editing = on; S.showMask = on; $('stage').classList.toggle('editing', on);
  if (!on) $('ring').hidden = true;
  $('btnMask').setAttribute('aria-pressed', on); invalidate();
}
/** 색상 | 조절 | 마스크. 마스크 탭을 여는 것이 곧 수정 시작이다 */
function setTab(t) {
  document.querySelectorAll('[data-tab]').forEach(b => { const on = b.dataset.tab === t; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; $('tab-' + b.dataset.tab).hidden = !on; });
  if (S.editing !== (t === 'mask')) setEditing(t === 'mask');
}
function syncPalette() {
  const grid = S.view === 'grid';
  [...$('palette').children].forEach((b, i) => { b.setAttribute('aria-pressed', grid ? S.gridSet.has(i) : i === S.sel); b.firstChild.style.background = PRESETS[i].hex; });
  $('colorName').textContent = grid ? `${S.gridSet.size}개 비교 중` : `${PRESETS[S.sel].name} ${PRESETS[S.sel].hex}`;
  try { localStorage.setItem('color', JSON.stringify([S.sel, PRESETS[CUSTOM].hex])); } catch { /* 저장소 차단 */ }
  window.Advisor?.update();
}
PRESETS.forEach((c, i) => {
  const b = document.createElement('button'); b.type = 'button'; b.title = c.hex; b.append(document.createElement('i'), c.name);
  b.onclick = () => {
    if (S.view === 'grid') {
      if (S.gridSet.has(i)) { if (S.gridSet.size > 1) S.gridSet.delete(i); }
      else if (S.gridSet.size >= GRID_MAX) return status(`한 번에 ${GRID_MAX}개까지 비교할 수 있어요. 다른 색을 먼저 빼주세요.`, true);
      else S.gridSet.add(i);
      buildGrid();
    } else S.sel = i;
    if (narrow.matches) { const s = $('palette'); s.scrollTo({ left: b.offsetLeft - s.offsetLeft - s.clientWidth / 2 + b.offsetWidth / 2, behavior: 'smooth' }); }
    status(''); syncPalette(); invalidate();
  };
  $('palette').append(b);
});
function setCustom(hex) {
  hex = hex.toUpperCase(); PRESETS[CUSTOM].hex = hex; $('picker').value = hex; $('hex').value = hex; $('palette').children[CUSTOM].title = hex;
  if (S.view === 'grid') buildGrid(); else S.sel = CUSTOM;
  syncPalette(); invalidate();
}
$('picker').oninput = e => setCustom(e.target.value);
$('hex').onchange = e => { const m = /^#?([0-9a-f]{6})$/i.exec(e.target.value.trim()); if (m) setCustom('#' + m[1]); else { e.target.value = PRESETS[CUSTOM].hex; status('색상 코드는 #D5CBB0 같은 여섯 자리로 입력해주세요.', true); } };

function syncSlider(id) {
  const i = $(id), v = +i.value; i.parentElement.querySelector('output').textContent = ('signed' in i.dataset && v > 0 ? '+' : '') + v + (i.dataset.unit || '');
}
function setSlider(id, v) { $(id).value = v; syncSlider(id); }
document.querySelectorAll('.slider input').forEach(i => {
  syncSlider(i.id);
  i.addEventListener('input', () => { syncSlider(i.id); if (i.id === 'rootTh') S.rootAuto = false; if (i.id === 'feather') { maskDirty = true; invalidate(); } else if (i.id !== 'brush') invalidate(); });
});
$('rootOn').onchange = e => { $('rootBox').hidden = !e.target.checked; invalidate(); };
$('btnRootAuto').onclick = () => { S.rootAuto = true; if (S.stats) setSlider('rootTh', autoRoot()); invalidate(); };
$('btnResetAdj').onclick = () => { for (const id of ['strength', 'bright', 'yellow', 'green']) setSlider(id, $(id).defaultValue); invalidate(); };
document.querySelectorAll('[data-tab]').forEach((b, i, all) => {
  b.onclick = () => setTab(b.dataset.tab);
  b.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const n = all[(i + d + all.length) % all.length]; setTab(n.dataset.tab); n.focus(); } };
});
$('btnMask').onclick = () => { const on = !S.showMask; if (on && S.view !== 'result') setView('result'); S.showMask = on; $('btnMask').setAttribute('aria-pressed', on); invalidate(); };
$('btnZoom').onclick = () => { if (S.zoom > 1.05) { S.zoom = 1; S.panX = S.panY = 0; layout(); } else focusHair(); };
document.querySelectorAll('[data-view]').forEach(b => b.onclick = () => setView(b.dataset.view));
document.querySelectorAll('[data-brush]').forEach(b => b.onclick = () => { S.brush = b.dataset.brush; setPressed('[data-brush]', x => x === b); });
$('btnUndo').onclick = undo; $('btnRedo').onclick = redo;
$('btnMaskAuto').onclick = () => S.autoMask && replaceMask(S.autoMask.slice());
$('btnMaskClear').onclick = () => replaceMask(new Uint8Array(S.w * S.h));
$('btnSave').onclick = () => exportImage(false);
$('btnSaveCmp').onclick = () => exportImage(true);
addEventListener('keydown', e => { if (S.editing && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && e.target.type !== 'text') { e.preventDefault(); e.shiftKey ? redo() : undo(); } });

$('file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
$('btnReplace').onclick = () => $('file').click();
let depth = 0;
addEventListener('dragenter', e => { e.preventDefault(); depth++; $('stage').classList.add('over'); });
addEventListener('dragleave', () => { if (--depth <= 0) { depth = 0; $('stage').classList.remove('over'); } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); depth = 0; $('stage').classList.remove('over'); openFile(e.dataTransfer.files[0]); });

// 테마
const root = document.documentElement, darkMq = matchMedia('(prefers-color-scheme: dark)');
const isDark = () => (root.dataset.theme || (darkMq.matches ? 'dark' : 'light')) === 'dark';
const syncTheme = () => { $('btnTheme').textContent = isDark() ? '밝게' : '어둡게'; };
try { const t = localStorage.getItem('theme'); if (t) root.dataset.theme = t; } catch { /* 저장소 차단 */ }
try {
  const [i, hex] = JSON.parse(localStorage.getItem('color')) || [];
  if (/^#[0-9A-F]{6}$/.test(hex)) { PRESETS[CUSTOM].hex = $('hex').value = $('picker').value = hex; }
  if (PRESETS[i]) S.sel = i;
} catch { /* 저장된 값 없음 */ }
$('btnTheme').onclick = () => { root.dataset.theme = isDark() ? 'light' : 'dark'; try { localStorage.setItem('theme', root.dataset.theme); } catch { /* 저장소 차단 */ } syncTheme(); };
darkMq.addEventListener('change', syncTheme); syncTheme();

// 시작
R = window.HairGL = createRenderer();
if (!R) status('이 브라우저는 WebGL2 를 지원하지 않아 실행할 수 없어요. 최신 Chrome, Safari, Edge, Firefox 에서 열어주세요.', true);
else loadSegmenter().catch(() => {});   // 사진을 고르는 동안 미리 받아 둔다
canvas.addEventListener('webglcontextlost', e => e.preventDefault());
canvas.addEventListener('webglcontextrestored', () => { R = window.HairGL = createRenderer(); if (S.work) { R.setImage(S.work, S.w, S.h); touchMask(fullRect()); } });
new ResizeObserver(() => { layout(); if (S.view === 'grid') invalidate(); }).observe($('stage'));
document.addEventListener('visibilitychange', () => { if (!document.hidden) invalidate(); });
if (isSecureContext && location.protocol !== 'file:') navigator.serviceWorker?.register('sw.js').catch(() => {});   // 두 번째부터 빠르게, 오프라인에서도
syncPalette();
