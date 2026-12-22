'use strict';
/* "이 색이 되려면?" 추천 엔진. 기준값·규칙·제품은 rules.json / products.json 에 있고 여기에는 계산만 있다.
 * AdvisorEngine 은 화면과 무관한 순수 계산이라 Node 에서도 불러 시험할 수 있다. */

const AdvisorEngine = (() => {
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const f = t => t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116;
  const inv = t => t ** 3 > 216 / 24389 ? t ** 3 : (116 * t - 16) / (24389 / 27);

  /** 선형 sRGB(0~1) ↔ CIELAB(D65) */
  function linToLab(r, g, b) {
    const x = f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047), y = f(0.2126729 * r + 0.7151522 * g + 0.072175 * b), z = f((0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883);
    return { L: 116 * y - 16, a: 500 * (x - y), b: 200 * (y - z) };
  }
  function labToLin({ L, a, b }) {
    const y = (L + 16) / 116, X = 0.95047 * inv(y + a / 500), Y = inv(y), Z = 1.08883 * inv(y - b / 200);
    return [3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, -0.969266 * X + 1.8760108 * Y + 0.041556 * Z, 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z].map(v => clamp(v, 0, 1));
  }
  const toLin = c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  const hexToLab = h => linToLab(...[1, 3, 5].map(i => toLin(parseInt(h.slice(i, i + 2), 16) / 255)));
  const labToHex = c => '#' + labToLin(c).map(v => Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055)).toString(16).padStart(2, '0')).join('').toUpperCase();

  /** 머리 픽셀 [L,a,b, L,a,b, ...] → 현재 바탕색과 뿌리 비율 */
  function analyze(px, cfg) {
    const n = px.length / 3, r = cfg.roots; if (n < 30) return null;
    const Ls = new Float32Array(n); for (let i = 0; i < n; i++) Ls[i] = px[i * 3]; Ls.sort();
    const mean = (lo, hi) => { let k = 0, L = 0, a = 0, b = 0; for (let i = 0; i < px.length; i += 3) if (px[i] >= lo && px[i] < hi) { k++; L += px[i]; a += px[i + 1]; b += px[i + 2]; } return { L: L / (k || 1), a: a / (k || 1), b: b / (k || 1) }; };
    let cut = Ls.findIndex(L => L >= r.maxL); if (cut < 0) cut = n;
    const rootRatio = cut / n;
    const roots = rootRatio >= r.minRatio && 1 - rootRatio >= r.minBrightRatio && mean(r.maxL, Infinity).L - mean(-Infinity, r.maxL).L >= r.minContrast;
    // 뿌리가 15% 보다 넓으면 남은 뿌리가 평균을 끌어내리므로 함께 뺀다
    return { ...mean(Math.max(Ls[Math.floor(n * cfg.dropDarkest)], roots ? r.maxL : -Infinity), Infinity), roots, rootRatio };
  }

  const levelOf = (c, levels) => levels.find(l => c.L >= l.minL && c.b <= l.maxB) || levels[levels.length - 1];

  function familyOf(c, families) {
    const C = Math.hypot(c.a, c.b), h = (Math.atan2(c.b, c.a) * 180 / Math.PI + 360) % 360;
    const inHue = ([x, y]) => x <= y ? h >= x && h < y : h >= x || h < y;
    const fam = families.find(q => c.L >= (q.minL ?? 0) && c.L <= (q.maxL ?? 100) && C >= (q.minC ?? 0) && C < (q.maxC ?? 999) && (!q.hue || inHue(q.hue)));
    return { ...(fam || families[families.length - 1]), C, h };
  }

  const OPS = { '=': (x, y) => x === y, '!=': (x, y) => x !== y, '<': (x, y) => x < y, '<=': (x, y) => x <= y, '>': (x, y) => x > y, '>=': (x, y) => x >= y, in: (x, y) => y.includes(x) };
  function test(when, ctx) {
    if (Array.isArray(when)) {
      const [k, op, v] = when;
      if (!(k in ctx) || !OPS[op]) throw new Error(`알 수 없는 조건: ${JSON.stringify(when)}`);
      return OPS[op](ctx[k], v);
    }
    if (when.all) return when.all.every(w => test(w, ctx));
    if (when.any) return when.any.some(w => test(w, ctx));
    throw new Error(`알 수 없는 조건: ${JSON.stringify(when)}`);
  }

  const mix = (x, y, t) => x + (y - x) * t;
  const uniq = l => [...new Set(l)];

  function advise(base, target, R, P) {
    const A = R.analysis, B = R.bleach, level = levelOf(base, R.levels), fam = familyOf(target, R.families);
    const lift = target.L - B.photoShade - base.L;
    let count = lift > B.tolerance ? Math.ceil((lift - B.tolerance) / B.liftPerSession) : 0;
    if (level.level < fam.requiredLevel) count = Math.max(1, count);
    const ctx = {
      family: fam.id, level: level.level, L: base.L, a: base.a, b: base.b, yellow: base.b >= A.yellowB, olive: base.a <= A.oliveA,
      roots: !!base.roots, rootRatio: base.rootRatio ?? 0, targetL: target.L, targetA: target.a, targetB: target.b, targetC: fam.C, targetHue: fam.h, lift, bleachCount: 0,
    };
    // 탈색 횟수를 올리는 규칙이 다른 규칙의 조건을 바꿀 수 있어 먼저 확정한다
    ctx.bleachCount = Math.min(B.max, count);
    for (const r of R.rules) if (r.minBleach && test(r.when, ctx)) ctx.bleachCount = Math.max(ctx.bleachCount, r.minBleach);
    const hit = R.rules.filter(r => test(r.when, ctx)), all = k => uniq(hit.flatMap(r => r[k] || []));
    const fill = t => t.replace(/\{(\w+)\}/g, (_, k) => ctx[k] ?? '');
    const verdict = ['low', 'mid', 'high'].find(v => hit.some(r => r.verdict === v)) || 'mid';
    const stepIds = all('steps'), avoidP = all('avoidProducts'), prodIds = all('products').filter(i => !avoidP.includes(i));

    // 예상 결과는 하나로 정하지 않고 밝은 쪽/어두운 쪽 두 끝만 낸다
    const goalL = Math.min(target.L - B.photoShade, base.L + Math.max(B.tolerance * 0.3, ctx.bleachCount * B.liftPerSession));
    const shift = hit.find(r => r.shift)?.shift || { a: 0, b: 0 };
    const end = o => ({ L: clamp(goalL + o.L, 5, 97), a: mix(base.a, target.a, o.reach) + shift.a, b: mix(base.b, target.b, o.reach) + shift.b });
    return {
      verdict, title: hit.find(r => r.title)?.title || '조건에 따라 가능', reasons: all('reason').slice(0, 2), warnings: all('warnings').map(fill), avoid: all('avoid'),
      steps: R.steps.filter(s => stepIds.includes(s.id)).map(s => fill(s.text)),
      products: P.products.filter(p => prodIds.includes(p.id)).map(p => ({
        ...p, fit: level.level < p.minLevel ? 'after' : level.level > p.maxLevel && !(p.effect.levels && ctx.roots) ? 'over' : 'ok',
      })),
      level, family: fam, ctx, hit: hit.map(r => r.id), outcome: { light: end(R.outcome.light), dark: end(R.outcome.dark) },
    };
  }

  /** 단계 수(소수 가능)에 해당하는 대표 색 */
  function typical(level, levels) {
    const s = [...levels].sort((x, y) => x.level - y.level), v = clamp(level, s[0].level, s[s.length - 1].level);
    const i = Math.min(s.length - 2, s.findIndex((l, k) => k === s.length - 1 || v < s[k + 1].level)), t = (v - s[i].level) / (s[i + 1].level - s[i].level);
    const p = s[i].typical, q = s[i + 1].typical;
    return { L: mix(p.L, q.L, t), a: mix(p.a, q.a, t), b: mix(p.b, q.b, t) };
  }

  /** 제품을 썼을 때의 색. side 는 light | dark */
  function applyProduct(base, target, product, cell, side, R) {
    const g = R.previewRange[side], e = product.effect;
    if (e.levels) {
      // 어두운 뿌리가 있으면 뿌리(가장 낮은 단계)에, 없으면 지금 바탕에 쓴다고 본다. 덜 밝아진 쪽이 '어두운 쪽'
      const min = Math.min(...R.levels.map(l => l.level)), lv = base.roots ? min : levelOf(base, R.levels).level;
      const from = typical(lv, R.levels), to = typical(lv + cell.levels * (side === 'dark' ? 0.7 : 1), R.levels);
      return { L: clamp((base.roots ? to.L : base.L + to.L - from.L) + g.L, 5, 97), a: to.a, b: to.b };
    }
    const [d0, d1] = R.previewRange.darkFade, to = e.to === 'target' ? target : e.to;
    const s = clamp(cell.strength * g.strength, 0, 1) * clamp((base.L - d0) / (d1 - d0), 0.1, 1);
    return { L: clamp(base.L + (e.L || 0) * s + g.L, 5, 97), a: mix(base.a, to.a, s), b: mix(base.b, to.b, s) };
  }

  /** 탈색은 가장 밝은 단계에 닿은 뒤의 칸을 뺀다(더 해도 밝아지지 않고 손상만 커진다) */
  function cellsOf(base, p, R) {
    if (!p.effect.levels || base.roots) return p.preview;
    const lv = levelOf(base, R.levels).level, max = Math.max(...R.levels.map(l => l.level));
    return p.preview.filter((_, i) => !i || lv + p.preview[i - 1].levels < max);
  }

  /** 손으로 고친 JSON 의 흔한 실수(없는 id)를 알려준다 */
  function check(R, P) {
    const bad = [], steps = R.steps.map(s => s.id), prods = P.products.map(p => p.id);
    for (const r of R.rules) {
      for (const s of r.steps || []) if (!steps.includes(s)) bad.push(`${r.id}: 단계 "${s}" 없음`);
      for (const p of [...r.products || [], ...r.avoidProducts || []]) if (!prods.includes(p)) bad.push(`${r.id}: 제품 "${p}" 없음`);
    }
    return bad;
  }
  return { analyze, advise, applyProduct, cellsOf, check, levelOf, typical, hexToLab, labToHex, labToLin, linToLab };
})();
if (typeof module !== 'undefined') module.exports = AdvisorEngine;

// ───────────── 화면 ─────────────
if (typeof document !== 'undefined') window.Advisor = (() => {
  const E = AdvisorEngine, VERDICT = { high: '가능성 높음', mid: '가능성 보통', low: '어려움' };
  let R = null, P = null, measured = null, base = null, edited = false, result = null, picked = null, pickedByUser = false, thumbsDirty = false, visible = false;

  const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids.filter(k => k != null)); return n; };
  const swatch = (c, label) => { const i = el('i'); i.style.background = E.labToHex(c); return el('span', { className: 'sw' }, i, label); };
  const notice = (...n) => { $('advNotice').replaceChildren(...n); $('advNotice').hidden = !n.length; };

  async function load() {
    try {
      if (location.protocol === 'file:') {
        // 브라우저가 파일로 연 페이지의 JSON 읽기를 막으므로 내장 사본을 쓰고, 그 사실을 화면에 밝힌다
        await new Promise((ok, no) => document.head.append(el('script', { src: 'advisor-data.js', onload: ok, onerror: no })));
        use(ADVISOR_DATA.rules, ADVISOR_DATA.products);
        const input = el('input', { type: 'file', accept: '.json', multiple: true, className: 'vh', id: 'advJson', onchange: e => readFiles(e.target.files) });
        notice('파일로 열어서 기본 규칙을 쓰는 중이에요. 직접 고친 rules.json, products.json을 적용하려면 ', el('label', { htmlFor: 'advJson', className: 'link' }, 'JSON 파일 선택'), input);
      } else {
        const get = async n => {
          const r = await fetch(n, { cache: 'no-cache' }); if (!r.ok) throw new Error(`${n} 을 찾을 수 없어요 (${r.status})`);
          try { return JSON.parse(await r.text()); } catch (e) { throw new Error(`${n} 문법 오류: ${e.message}`); }
        };
        const [r, p] = await Promise.all([get('rules.json'), get('products.json')]); use(r, p);
      }
    } catch (e) { fail(e); }
  }
  function use(r, p) {
    const bad = E.check(r, p); if (bad.length) throw new Error(bad.join(', '));
    R = r; P = p; notice(); $('advDisclaimer').textContent = R.guides.disclaimer;
    for (const [id, k] of [['advTime', 'time'], ['advRisk', 'risk']]) $(id).replaceChildren(...R.guides[k].map(t => el('li', {}, t)));
    measure();
  }
  const fail = e => { console.error(e); notice(`추천 규칙을 읽지 못했어요. ${e.message || ''}`); };
  async function readFiles(files) {
    let r = R, p = P;
    try {
      for (const f of files) { let j; try { j = JSON.parse(await f.text()); } catch (e) { throw new Error(`${f.name} 문법 오류: ${e.message}`); } if (j.rules) r = j; else if (j.products) p = j; else throw new Error(`${f.name} 은 규칙이나 제품 파일이 아니에요`); }
      use(r, p); if (files.length) notice(`${[...files].map(f => f.name).join(', ')} 적용됨 (이 페이지를 닫을 때까지)`);
    } catch (e) { fail(e); }
  }

  /** 사진의 머리 픽셀에서 바탕색을 다시 잰다 */
  function measure() {
    if (!R || !S.samples || !S.mask) return;
    const { idx, cie } = S.samples, px = new Float32Array(cie.length); let n = 0;
    for (let k = 0; k < idx.length; k++) if (S.mask[idx[k]] >= 128) { px[n++] = cie[k * 3]; px[n++] = cie[k * 3 + 1]; px[n++] = cie[k * 3 + 2]; }
    measured = E.analyze(px.subarray(0, n), R.analysis);
    if (!edited || !base) base = measured && { ...measured };
    syncBase(); update();
  }
  function reset() { edited = false; base = measured && { ...measured }; syncBase(); update(); }

  function syncBase() {
    if (!base) return;
    setSlider('baseLevel', E.levelOf(base, R.levels).level);
    setSlider('baseL', Math.round(base.L)); setSlider('baseB', Math.round(base.b)); setSlider('baseA', Math.round(base.a));
    $('baseRoots').checked = base.roots; $('btnBaseReset').hidden = !edited;
  }

  function update() {
    const ready = !!(R && base); $('advisor').inert = !ready; $('advEmpty').hidden = ready; $('advBody').hidden = $('advMini').hidden = !ready;
    if (!ready) return;
    const color = PRESETS[S.sel], target = E.hexToLab(color.hex);
    try { result = E.advise(base, target, R, P); } catch (e) { return fail(e); }
    const r = result;
    $('baseSwatch').replaceChildren(swatch(base, `${r.level.level}단계 · ${r.level.name}`));
    $('baseFlags').replaceChildren(...[
      r.ctx.olive && '올리브/초록기 있음', r.ctx.yellow && '노란기 많음', r.ctx.roots && `뿌리 탈색 필요 (어두운 부분 약 ${Math.round(base.rootRatio * 100)}%)`,
    ].filter(Boolean).map(t => el('li', {}, t)));
    $('advTarget').replaceChildren(swatch(target, `${color.name} · ${r.family.name}`));
    $('advVerdict').textContent = VERDICT[r.verdict]; $('advVerdict').dataset.v = r.verdict;
    $('advTitle').textContent = r.title; $('advReason').textContent = r.reasons.join(' ');
    $('advOutcome').replaceChildren(swatch(r.outcome.light, '밝은 쪽'), swatch(r.outcome.dark, '어두운 쪽'));
    $('advWarn').replaceChildren(...[...r.warnings, ...r.avoid.map(a => `비추천: ${a}`)].map(t => el('li', {}, t))); $('advWarn').hidden = !$('advWarn').children.length;
    $('advSteps').replaceChildren(...r.steps.map(t => el('li', {}, t)));
    $('miniVerdict').textContent = VERDICT[r.verdict]; $('miniVerdict').dataset.v = r.verdict; $('miniTitle').textContent = r.title;

    if (!pickedByUser || !r.products.some(p => p.id === picked)) { pickedByUser = false; picked = (r.products.find(p => p.type === '토너') || r.products[r.products.length - 1])?.id; }
    $('advProducts').replaceChildren(...r.products.map(p => {
      const b = el('button', { type: 'button', onclick: () => { const x = $('advProducts').scrollLeft; picked = p.id; pickedByUser = true; update(); $('advProducts').scrollLeft = x; $('advProducts').querySelector('[aria-pressed=true]')?.focus({ preventScroll: true }); } },
        el('strong', {}, p.name), el('span', {}, p.type + (p.fit === 'after' ? ` · ${p.minLevel}단계부터` : p.fit === 'over' ? ' · 지금은 필요 없음' : '')));
      b.setAttribute('aria-pressed', p.id === picked);
      return el('li', {}, b);
    }));
    buildThumbs(target);
  }

  function buildThumbs(target) {
    const p = result.products.find(q => q.id === picked); $('advPreview').hidden = !p; if (!p) return;
    const cells = E.cellsOf(base, p, R), bleachRoots = !!p.effect.levels && base.roots;
    $('advPreviewTitle').textContent = `${p.name} 예상 변화${bleachRoots ? ' (뿌리에만)' : ''}`;
    const time = p.minMinutes == null && p.maxMinutes == null ? '제품 설명서 확인' : p.maxMinutes == null ? `${p.minMinutes}분부터 확인, 최대는 제품 설명서` : `${p.minMinutes}~${p.maxMinutes}분`;
    $('advInfo').textContent = `${p.direction} · 시간: ${time} · 바탕 ${p.minLevel}~${p.maxLevel}단계용`;
    $('advCautions').replaceChildren(...p.cautions.map(t => el('li', {}, t)));
    $('advThumbs').style.setProperty('--n', cells.length);
    $('advThumbs').replaceChildren(...['light', 'dark'].flatMap(side => cells.map(cell => {
      const c = E.applyProduct(base, target, p, cell, side, R), fig = el('figure', {}, el('canvas'), el('figcaption', {}, swatch(c, `${cell.label} · ${side === 'light' ? '밝은 쪽' : '어두운 쪽'}`)));
      fig.color = c; fig.rootMode = bleachRoots ? 2 : base.roots; return fig;
    })));
    thumbsDirty = true; if (visible) invalidate();
  }

  const okOf = c => { const q = E.labToLin(c); return linOklab(...q); };
  /** app.js 의 render() 가 본 화면을 그리기 직전에 부른다. 같은 WebGL 캔버스를 잠시 빌려 쓴다 */
  function draw() {
    if (!visible || !thumbsDirty || !result || !S.stats?.total) return;
    const figs = $('advThumbs').children; if (!figs.length || !figs[0].clientWidth) return;
    thumbsDirty = false;
    const { rect, ratio } = gridCrop(), w = clamp(Math.round(figs[0].clientWidth * Math.min(2, devicePixelRatio || 1)), 80, 700), h = Math.round(w * ratio), from = okOf(base);
    // 색을 입히는 제품은 어두운 뿌리를 못 밝히므로 뿌리를 그대로 둔다. 뿌리 탈색은 반대로 뿌리만 바꾼다
    const rootTh = okOf({ L: R.analysis.roots.maxL, a: 0, b: 0 })[0];
    for (const fig of figs) {
      const c = fig.firstChild, to = okOf(fig.color); if (c.width !== w) c.width = w; if (c.height !== h) c.height = h;
      window.HairGL.draw(shiftParams(from, to, fig.rootMode, rootTh), w, h, { rect, sub: true });
      c.getContext('2d').drawImage(canvas, 0, 0, w, h, 0, 0, w, h);
    }
  }

  // 직접 수정
  $('baseLevel').addEventListener('input', () => { Object.assign(base, E.typical(val('baseLevel'), R.levels)); edited = true; syncBase(); update(); });
  for (const [id, k] of [['baseL', 'L'], ['baseA', 'a'], ['baseB', 'b']]) $(id).addEventListener('input', () => { base[k] = val(id); edited = true; syncBase(); update(); });
  $('baseRoots').onchange = e => { base.roots = e.target.checked; edited = true; syncBase(); update(); };
  $('btnBaseReset').onclick = reset;
  $('advMini').onclick = () => scrollTo({ top: $('advisor').getBoundingClientRect().top + scrollY - 12, behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth' });
  // 화면에 보일 때만 미리보기를 그린다
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && thumbsDirty) invalidate(); }, { rootMargin: '200px' }).observe($('advPreview'));
  $('btnBaseReset').closest('.card').querySelector('details').open = !narrow.matches;
  let lastW = 0; new ResizeObserver(() => { const w = $('advThumbs').clientWidth; if (w && w !== lastW) { lastW = w; thumbsDirty = true; invalidate(); } }).observe($('advThumbs'));
  load();
  return { measure, update, draw, newPhoto() { edited = false; base = measured = null; pickedByUser = false; }, get result() { return result; }, get base() { return base; } };
})();
