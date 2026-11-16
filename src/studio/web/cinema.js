/* Cinema Studio tab for the Studio web UI.
   Loaded after the main script and uses its globals: $, $$, esc, api, toast, known, poll, src, setSrc, mode, setMode, openLb, loadGallery.
   Choices are sent to /api/cinema/compose, which joins tested phrases by the LTX rules (no trained model). */
(async () => {
const root = $('#cineRoot'); if (!root) return;
let CAT;
try { CAT = await api('/api/cinema/catalog'); }
catch (e) { root.innerHTML = `<div class="hint">Cinema Studio could not load its catalog: ${esc(e.message)}</div>`; return; }

const C = { moves: [], emotion: null, level: 2, yaw: 0, pitch: 0, distance: '', orientation: 'landscape', seconds: '5' };
const GROUPS = [
  ['Shot', [['shot_size', 'Shot size'], ['angle', 'Angle']]],
  ['Camera move', [['moves', 'Move · up to 2, in the order you tap'], ['tempo', 'Tempo']]],
  ['Look', [['camera', 'Camera'], ['lens', 'Lens'], ['focal', 'Focal length'], ['aperture', 'Aperture']]],
  ['Light', [['light_direction', 'Direction'], ['light_color', 'Colour']]],
  ['Film', [['genre', 'Genre'], ['decade', 'Decade'], ['grade', 'Colour grade']]],
];
const keys = g => Object.keys(CAT[g]).filter(k => !k.startsWith('_'));

document.head.insertAdjacentHTML('beforeend', `<style>
.cg{border:1px solid var(--line);border-radius:16px;background:rgba(0,0,0,.18);margin-top:10px;overflow:hidden}
.cg summary{list-style:none;cursor:pointer;padding:12px 14px;font:600 13px Inter;display:flex;gap:8px;align-items:center}
.cg summary::-webkit-details-marker{display:none}.cg summary:after{content:"▾";margin-left:auto;color:var(--dim);transition:.2s}
.cg[open] summary:after{transform:rotate(180deg)}.cg summary em{font-style:normal;font-weight:500;color:var(--mute);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:62%}
.cg .in{padding:0 12px 14px}.cg .lbl{margin:12px 2px 7px}.cg .chip{padding:7px 10px;font-size:12.5px}
.chip.risk{border-style:dashed}.chip .ord{display:inline-grid;place-items:center;width:16px;height:16px;border-radius:50%;background:var(--a2);color:#04121a;font:700 10px Inter;margin-right:5px}
.cin{width:100%;padding:11px 12px;border-radius:12px;border:1px solid var(--line);background:rgba(0,0,0,.28);color:var(--ink);font:14px Inter;outline:none;margin-top:8px}
.wheel{display:flex;gap:14px;align-items:center;flex-wrap:wrap}.wheel svg{width:210px;height:210px;flex:none}
.wheel path,.wheel circle{cursor:pointer;opacity:.5;transition:.2s;stroke:#05060f;stroke-width:2}.wheel .on{opacity:1;filter:drop-shadow(0 0 8px rgba(255,255,255,.5))}
.wheel text{font:600 10px Inter;fill:#05060f;pointer-events:none}.wheel .mid{fill:#eef0ff}
.pad{display:grid;grid-template-columns:44px repeat(5,1fr);gap:5px;align-items:center;font-size:11px;color:var(--dim)}
.pad button{height:34px;border-radius:9px;border:1px solid var(--line);background:var(--panel2);color:var(--mute);cursor:pointer;font-size:14px}
.pad button.on{background:rgba(34,211,238,.25);border-color:var(--a2);color:#fff;box-shadow:0 0 14px rgba(34,211,238,.35)}
.pad .h{text-align:center}.warn{margin:8px 0 0;padding:0;list-style:none}.warn li{font-size:12px;color:#fde68a;padding:6px 10px;border-radius:10px;background:rgba(253,230,138,.08);border:1px solid rgba(253,230,138,.2);margin-top:6px}
.go2{width:100%;margin-top:10px;padding:13px;border-radius:16px;border:1px solid rgba(34,211,238,.45);background:rgba(34,211,238,.1);color:#a5f3fc;font:700 14px "Space Grotesk";cursor:pointer}
.go2:disabled{opacity:.5}
@media(min-width:1100px){.left{max-height:calc(100dvh - 120px);overflow-y:auto;scrollbar-width:thin;padding-right:4px}}
</style>`);

/* ── markup ── */
const chipsFor = g => keys(g).map(k => {
  const o = CAT[g][k], risk = g === 'moves' && o.ltx !== 'ok' || g === 'tempo' && o.ltx && o.ltx !== 'ok';
  return `<button class="chip${risk ? ' risk' : ''}${g !== 'moves' && k === 'auto' ? ' on' : ''}" data-v="${esc(k)}" title="${esc(o.phrase || '')}">${esc(o.label)}${risk ? ' ⚠' : ''}</button>`;
}).join('');
const EMO = keys('emotion').filter(k => k !== 'blank');
const seg = (i, n) => { const a0 = (i * 360 / n - 90 - 180 / n) * Math.PI / 180, a1 = ((i + 1) * 360 / n - 90 - 180 / n) * Math.PI / 180, R = 100, r = 40, c = 105;
  const p = (rad, a) => `${(c + rad * Math.cos(a)).toFixed(1)},${(c + rad * Math.sin(a)).toFixed(1)}`;
  const am = (a0 + a1) / 2; return { d: `M${p(r, a0)} L${p(R, a0)} A${R},${R} 0 0 1 ${p(R, a1)} L${p(r, a1)} A${r},${r} 0 0 0 ${p(r, a0)}Z`, tx: c + 70 * Math.cos(am), ty: c + 70 * Math.sin(am) + 3 }; };
root.innerHTML = `
  <div class="lbl">What happens in the shot</div>
  <textarea id="cAction" class="small" placeholder="He throws grain into the fire and sparks leap up as he begins to chant…"></textarea>
  <input class="cin" id="cWho" placeholder="Who is in it (e.g. the old exorcist) · optional">
  <input class="cin" id="cSound" placeholder="What we hear (e.g. crackling fire, low chanting) · optional">
  ${GROUPS.map(([name, parts], gi) => `<details class="cg"${gi < 2 ? ' open' : ''}><summary>${name}<em data-sum="${gi}"></em></summary><div class="in">
     ${parts.map(([g, label]) => `<div class="lbl">${label}</div><div class="chips" data-ck="${g}">${chipsFor(g)}</div>`).join('')}</div></details>`).join('')}
  <details class="cg"><summary>Emotion<em id="emoSum"></em></summary><div class="in"><div class="wheel">
     <svg viewBox="0 0 210 210">${EMO.map((k, i) => { const s = seg(i, EMO.length); return `<path d="${s.d}" fill="${CAT.emotion[k].color}" data-e="${k}"></path><text x="${s.tx.toFixed(1)}" y="${s.ty.toFixed(1)}" text-anchor="middle">${esc(CAT.emotion[k].label)}</text>`; }).join('')}
       <circle cx="105" cy="105" r="36" fill="${CAT.emotion.blank.color}" data-e="blank"></circle><text class="mid" x="105" y="103" text-anchor="middle">Blank</text><text class="mid" x="105" y="115" text-anchor="middle">uncanny</text></svg>
     <div style="flex:1;min-width:140px"><div class="lbl" style="margin-top:0">Strength</div>
       <div class="chips" id="emoLvl"><button class="chip" data-v="1">Subtle</button><button class="chip on" data-v="2">Clear</button><button class="chip" data-v="3">Strong</button></div>
       <div class="hint" id="emoTxt" style="text-align:left">Tap a colour. Tap it again to clear.</div></div></div></div></details>
  <details class="cg"><summary>Format<em id="fmtSum">Landscape · 5 s</em></summary><div class="in">
     <div class="lbl">Shape</div><div class="chips" data-cf="orientation"><button class="chip on" data-v="landscape">Landscape</button><button class="chip" data-v="vertical">Vertical</button><button class="chip" data-v="square">Square</button></div>
     <div class="lbl">Length</div><div class="chips" data-cf="seconds"><button class="chip" data-v="3">3 s</button><button class="chip on" data-v="5">5 s</button><button class="chip" data-v="8">8 s</button><button class="chip" data-v="10">10 s</button></div></div></details>
  <details class="cg" id="angBox"><summary>3D Angle · reshoot the still<em id="angSum"></em></summary><div class="in">
     <div class="hint" id="angHint" style="text-align:left">Choose a start image above first. This makes a new still of the same scene from another camera position; animate it afterwards.</div>
     <div class="pad" id="pad"><span></span>${['Left 90°', 'Left 45°', 'Front', 'Right 45°', 'Right 90°'].map(t => `<span class="h">${t}</span>`).join('')}
       ${[[90, 'Top'], [30, 'High'], [0, 'Eye'], [-30, 'Low']].map(([p, t]) => `<span>${t}</span>` + [-90, -45, 0, 45, 90].map(y => `<button data-y="${y}" data-p="${p}">${p == 90 ? '⤓' : y == 0 && p == 0 ? '◉' : '•'}</button>`).join('')).join('')}</div>
     <div class="chips" style="margin-top:10px" id="angMore"><button class="chip" data-y="180" data-p="0">From behind</button><button class="chip" data-d="closer">Closer</button><button class="chip" data-d="farther">Farther</button></div>
     <button class="go2" id="angGo">Reshoot at this angle ↻</button></div></details>
  <div class="lbl"><span>Prompts · edit freely</span><span id="cState" style="color:var(--dim);font-weight:500;letter-spacing:0;text-transform:none"></span></div>
  <textarea id="cStill" class="small" placeholder="Still prompt (first frame)"></textarea>
  <textarea id="cMotion" class="small" style="margin-top:8px" placeholder="Motion prompt (what LTX animates)"></textarea>
  <ul class="warn" id="cWarn"></ul>
  <button class="go2" id="cStillBtn">Make the still ✦</button>`;

/* ── state + live compose ── */
let edited = { still: false, motion: false }, tmr;
const choices = () => ({ ...C, scene: $('#prompt').value.trim(), action: $('#cAction').value.trim(), who: $('#cWho').value.trim() || 'the subject', sound: $('#cSound').value.trim(),
  emotion: C.emotion ? { name: C.emotion, level: C.level } : null });
async function recompose() {
  try { const b = await api('/api/cinema/compose', { method: 'POST', body: JSON.stringify({ choices: choices() }) });
    if (!edited.still) $('#cStill').value = b.draft_still_prompt; if (!edited.motion) $('#cMotion').value = b.draft_motion_prompt;
    $('#cWarn').innerHTML = b.warnings.map(w => `<li>⚠ ${esc(w)}</li>`).join(''); C._grade = b.grade_filter;
    $('#cState').textContent = (edited.still || edited.motion) ? 'edited by you · tap to reset' : 'written from your choices'; } catch (e) { $('#cState').textContent = e.message; }
  GROUPS.forEach(([, parts], gi) => { const t = parts.map(([g]) => g === 'moves' ? C.moves.map(m => CAT.moves[m].label).join(' → ') : (C[g] && C[g] !== 'auto' ? CAT[g][C[g]].label : '')).filter(Boolean).join(' · '); root.querySelector(`[data-sum="${gi}"]`).textContent = t; });
}
const later = () => { clearTimeout(tmr); tmr = setTimeout(recompose, 350); };
$('#cState').onclick = () => { edited = { still: false, motion: false }; recompose(); };
$('#cStill').oninput = () => { edited.still = true; $('#cState').textContent = 'edited by you · tap to reset'; };
$('#cMotion').oninput = () => { edited.motion = true; $('#cState').textContent = 'edited by you · tap to reset'; };
['#cAction', '#cWho', '#cSound', '#prompt'].forEach(s => $(s).addEventListener('input', () => { if (mode === 'cinema') later(); }));

root.querySelectorAll('.chips[data-ck]').forEach(g => g.onclick = e => { const b = e.target.closest('.chip'); if (!b) return; const k = g.dataset.ck, v = b.dataset.v;
  if (k === 'moves') { const i = C.moves.indexOf(v); if (i >= 0) C.moves.splice(i, 1); else { if (C.moves.length >= 2) C.moves.shift(); C.moves.push(v); }
    g.querySelectorAll('.chip').forEach(c => { const n = C.moves.indexOf(c.dataset.v); c.classList.toggle('on', n >= 0); const o = CAT.moves[c.dataset.v];
      c.innerHTML = (n >= 0 ? `<span class="ord">${n + 1}</span>` : '') + esc(o.label) + (o.ltx !== 'ok' ? ' ⚠' : ''); }); }
  else { C[k] = v; g.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', c === b)); }
  later(); });
root.querySelectorAll('.chips[data-cf]').forEach(g => g.onclick = e => { const b = e.target.closest('.chip'); if (!b) return; C[g.dataset.cf] = b.dataset.v;
  g.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', c === b)); $('#fmtSum').textContent = C.orientation[0].toUpperCase() + C.orientation.slice(1) + ' · ' + C.seconds + ' s'; });
const emoShow = () => { root.querySelectorAll('.wheel [data-e]').forEach(p => p.classList.toggle('on', p.dataset.e === C.emotion));
  const t = C.emotion ? CAT.emotion[C.emotion].levels[C.level - 1] : ''; $('#emoTxt').textContent = t ? '“…' + t + '”' : 'Tap a colour. Tap it again to clear.';
  $('#emoSum').textContent = C.emotion ? CAT.emotion[C.emotion].label + ' · ' + ['Subtle', 'Clear', 'Strong'][C.level - 1] : ''; later(); };
root.querySelector('.wheel svg').onclick = e => { const k = e.target.dataset.e; if (!k) return; C.emotion = C.emotion === k ? null : k; emoShow(); };
$('#emoLvl').onclick = e => { const b = e.target.closest('.chip'); if (!b) return; C.level = +b.dataset.v; $$('#emoLvl .chip').forEach(c => c.classList.toggle('on', c === b)); emoShow(); };

/* ── 3D angle ── */
const angShow = () => { $$('#pad button').forEach(b => b.classList.toggle('on', +b.dataset.y === C.yaw && +b.dataset.p === C.pitch));
  $$('#angMore .chip').forEach(c => c.classList.toggle('on', c.dataset.d ? c.dataset.d === C.distance : (+c.dataset.y === C.yaw && +c.dataset.p === C.pitch)));
  const y = C.yaw, p = C.pitch; $('#angSum').textContent = (y === 180 ? 'Behind' : y === 0 ? 'Front' : (y < 0 ? 'Left ' : 'Right ') + Math.abs(y) + '°') + ' · ' + (p >= 70 ? 'top-down' : p > 0 ? 'high' : p < 0 ? 'low' : 'eye level') + (C.distance ? ' · ' + C.distance : '');
  const has = typeof src !== 'undefined' && !!src; $('#angHint').classList.toggle('hide', has); $('#angGo').disabled = !has; };
$('#pad').onclick = e => { const b = e.target.closest('button'); if (!b) return; C.yaw = +b.dataset.y; C.pitch = +b.dataset.p; angShow(); };
$('#angMore').onclick = e => { const b = e.target.closest('.chip'); if (!b) return; if (b.dataset.d) C.distance = C.distance === b.dataset.d ? '' : b.dataset.d; else { C.yaw = 180; C.pitch = 0; } angShow(); };
const _setSrc = setSrc; setSrc = function (u) { _setSrc(u); angShow(); };
$('#angGo').onclick = async () => { if (!src) return toast('Choose a start image first'); const b = $('#angGo'); b.disabled = true;
  try { const j = await api('/api/cinema/angle', { method: 'POST', body: JSON.stringify({ image: src, yaw: C.yaw, pitch: C.pitch, distance: C.distance, subject: $('#cWho').value.trim() || 'the person' }) });
    toast('New angle is rendering · ' + (j.note || 'it will appear in the gallery')); known.add(j.job_id); await poll(); } catch (e) { toast(e.message); } b.disabled = false; };

/* ── actions ── */
$('#cStillBtn').onclick = async () => { if (!$('#prompt').value.trim() && !$('#cStill').value.trim()) return toast('Describe the scene first'); const b = $('#cStillBtn'); b.disabled = true;
  try { const j = await api('/api/cinema/still', { method: 'POST', body: JSON.stringify({ choices: choices(), still_prompt: $('#cStill').value, image: src, orientation: C.orientation }) });
    toast('Still is rendering · then tap it and choose Cinema to animate'); known.add(j.job_id); await poll(); } catch (e) { toast(e.message); } b.disabled = false; };
window.cineGo = async () => { if (!$('#cMotion').value.trim() && !$('#cAction').value.trim()) return toast('Say what happens in the shot');
  const g = $('#go'); g.disabled = true;
  try { const j = await api('/api/cinema/shot', { method: 'POST', body: JSON.stringify({ choices: choices(), still_prompt: $('#cStill').value, motion_prompt: $('#cMotion').value, image: src, orientation: C.orientation, seconds: +C.seconds }) });
    toast(src ? 'Shot is rendering from your still' : 'Shot is rendering (no start image: text to video)'); known.add(j.job_id); await poll(); } catch (e) { toast(e.message); } g.disabled = false; };
window.cineEnter = () => { angShow(); recompose(); };

/* ── lightbox extras: send to Cinema, grade ── */
const _open = openLb; openLb = function (i) { _open(i); const a = $('#lbActs');
  if (i.local) { a._item = null; return; }      // a film file shown from the Director page, not a library item
  if (i.kind === 'image') a.insertAdjacentHTML('beforeend', `<button class="act" data-cine="use">Use in Cinema</button>`);
  if (i.kind !== 'audio') a.insertAdjacentHTML('beforeend', `<button class="act" data-cine="grade">Colour grade</button>`); a._item = i; };
$('#lbActs').addEventListener('click', async e => { const x = e.target.dataset.cine, g = e.target.dataset.grade, i = $('#lbActs')._item; if (!i) return;
  if (x === 'use') { closeLb(); window.go ? go('cinema') : setMode('cinema'); setSrc(i.url); toast('Pick the move and say what happens'); }
  if (x === 'grade') $('#lbActs').insertAdjacentHTML('beforeend', `<div class="chips" style="flex-basis:100%">${keys('grade').filter(k => k !== 'auto').map(k => `<button class="chip" data-grade="${k}">${esc(CAT.grade[k].label)}</button>`).join('')}</div>`);
  if (g) { toast('Grading…'); try { const r = await api('/api/cinema/grade', { method: 'POST', body: JSON.stringify({ url: i.url, grade: g }) }); toast('Saved as a new copy: ' + r.grade); closeLb(); loadGallery(true); } catch (err) { toast(err.message); } } });

angShow(); if (mode === 'cinema') recompose();
})();
