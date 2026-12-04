/* Director (films, bible, scenes, watchers) and Creator tools pages for the Studio web UI.
   Uses the main script's globals: $, $$, esc, api, toast, pickMedia, openLb, loadGallery, qCount. */
(() => {
document.head.insertAdjacentHTML('beforeend', `<style>
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.grow{flex:1}
.h2{font:700 17px "Inter Tight";margin:0}.sub{color:var(--dim);font-size:12.5px}
.tag{display:inline-flex;align-items:center;gap:6px;font:600 11px Inter;letter-spacing:.04em;padding:4px 9px;border-radius:7px;border:1px solid var(--line2);color:var(--mute);background:var(--s2);white-space:nowrap}
.tag.ok{color:var(--ok);border-color:rgba(74,222,128,.4);background:rgba(74,222,128,.08)}.tag.bad{color:var(--bad);border-color:rgba(248,113,113,.45);background:rgba(248,113,113,.08)}
.tag.warn{color:var(--warn);border-color:rgba(251,191,36,.4);background:rgba(251,191,36,.08)}.tag.acc{color:var(--acc);border-color:rgba(215,255,62,.4);background:rgba(215,255,62,.07)}
.mono{font:500 12px/1.5 "JetBrains Mono";color:var(--mute)}
.dgrid{display:grid;gap:16px;grid-template-columns:minmax(0,1fr)}.dgrid>*{min-width:0}.says div{overflow-wrap:anywhere}.pd{padding:16px 18px}
.says{display:grid;gap:6px;margin-top:12px}.says div{font-size:12.5px;padding:8px 11px;border-radius:9px;background:var(--bg);border:1px solid var(--line)}
.says .p{border-color:rgba(248,113,113,.35);color:#fecaca}.says .n{border-color:rgba(215,255,62,.3);color:#e8ffa0;font-family:"JetBrains Mono";font-size:11.5px}
.tl{display:flex;gap:0;overflow-x:auto;padding:4px 2px 12px;align-items:stretch}
.shot{flex:none;width:236px;background:var(--s2);border:1px solid var(--line);border-radius:12px;overflow:hidden;cursor:pointer;display:flex;flex-direction:column}
.shot:hover{border-color:var(--line2)}.shot.sel{border-color:var(--acc)}
.shot .th{aspect-ratio:16/9;background:#000;position:relative}.shot .th img,.shot .th video{width:100%;height:100%;object-fit:cover;display:block}
.shot .th .tag{position:absolute;left:8px;top:8px}.shot .th .k{position:absolute;right:8px;top:8px;font:600 10px Inter;letter-spacing:.08em;text-transform:uppercase;padding:3px 7px;border-radius:6px;background:rgba(9,9,11,.75);color:var(--mute)}
.shot .bd{padding:10px 11px;display:grid;gap:6px}.shot .bd b{font:700 14px "Inter Tight"}
.bar{height:5px;border-radius:5px;background:var(--s3);position:relative;overflow:hidden}.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:5px;background:var(--ok)}.bar i.low{background:var(--bad)}
.bar u{position:absolute;top:-2px;bottom:-2px;width:2px;background:#fff;opacity:.7}
.join{flex:none;width:74px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:5px;color:var(--dim);font:600 9.5px Inter;letter-spacing:.06em;text-transform:uppercase;text-align:center;padding:0 4px}
.join .ln{height:2px;width:100%;background:var(--line2);position:relative}.join.cont .ln{background:var(--ok)}.join.bad .ln{background:var(--bad)}.join.chk .ln{background:var(--warn)}
.join.cut .ln:after{content:"";position:absolute;left:50%;top:-6px;width:2px;height:14px;background:var(--mute);transform:rotate(18deg)}
.join.cont{color:var(--ok)}.join.bad{color:var(--bad)}.join.chk{color:var(--warn)}
.detail{display:grid;gap:14px;grid-template-columns:1fr}@media(min-width:1000px){.detail{grid-template-columns:1.1fr 1fr}}
.kv{display:grid;grid-template-columns:auto 1fr;gap:5px 14px;font-size:12.5px}.kv span{color:var(--dim)}
.chars{display:grid;gap:14px;grid-template-columns:repeat(auto-fill,minmax(300px,1fr))}
.chr img{width:100%;display:block;border-radius:12px 12px 0 0;cursor:zoom-in;aspect-ratio:16/7;object-fit:cover;object-position:top left}
.tools{display:grid;gap:14px;grid-template-columns:repeat(auto-fill,minmax(250px,1fr))}
.tool{padding:16px;cursor:pointer;display:grid;gap:8px;transition:border .15s}.tool:hover{border-color:var(--acc)}.tool b{font:700 15px "Inter Tight"}.tool p{margin:0;color:var(--dim);font-size:12.5px}
.tool .ic{width:36px;height:36px;border-radius:10px;background:var(--s3);display:grid;place-items:center;color:var(--acc);font-size:17px}
.form{display:grid;gap:4px;max-width:720px}.form .lbl{margin-top:14px}
.picked{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}.picked img,.picked video{width:74px;height:74px;object-fit:cover;border-radius:9px;border:1px solid var(--line)}
.picked .aud{padding:8px 10px;border-radius:9px;border:1px solid var(--line);font-size:12px;color:var(--mute);background:var(--s2)}
pre.raw{margin:0;padding:14px;border-radius:12px;background:var(--bg);border:1px solid var(--line);font:11.5px/1.5 "JetBrains Mono";color:#c4c4cc;overflow:auto;max-height:520px;white-space:pre-wrap}
.seg{display:grid;grid-template-columns:70px 1fr 1fr;gap:8px;align-items:start;margin-top:8px}.seg span{font:500 11px "JetBrains Mono";color:var(--dim);padding-top:10px}
</style>`);
const ff = p => '/filmfile?p=' + encodeURIComponent(p);
const J = (p, body) => api(p, { method: 'POST', body: JSON.stringify(body || {}) });

/* ───────────────────────── queue: film + creator jobs ───────────────────────── */
let dtimer; const watching = {};
window.dqueue = async () => { let r; try { r = await api('/api/director/jobs?limit=10'); } catch { return; }
  window._drunning = r.jobs.filter(j => j.running).length; if (window.qCount) qCount();
  $('#dqueue').innerHTML = r.jobs.map(j => `<div class="job ${j.running ? 'run' : ''}" data-j="${j.job_id}" style="cursor:pointer;flex-wrap:wrap"><div class="ic">◎</div><div class="t"><b>${esc(j.kind.replace(/_/g, ' '))}${j.note ? ' · ' + esc(String(j.note).split('/').pop()) : ''}</b><span>${j.running ? 'running' : 'finished'} · started ${esc(j.started.slice(11))}</span></div><pre class="hide" style="flex-basis:100%"></pre></div>`).join('') || '<div class="hint">No film or creator jobs yet</div>';
  for (const [id, cb] of Object.entries(watching)) { const j = r.jobs.find(x => x.job_id === id); if (j && !j.running) { delete watching[id]; try { cb(); } catch {} } }
  clearTimeout(dtimer); dtimer = setTimeout(window.dqueue, window._drunning ? 4000 : 20000); };
$('#dqueue').onclick = async e => { const d = e.target.closest('[data-j]'); if (!d) return; const pre = d.querySelector('pre'); pre.classList.toggle('hide');
  if (!pre.classList.contains('hide')) { const s = await api('/api/director/job/' + d.dataset.j + '?tail=14'); pre.textContent = s.log_tail.join('\n') || '(no output yet)'; } };
const started = (r, what, done) => { if (r.job_id) { toast(what + ' started · see Queue'); if (done) watching[r.job_id] = done; window.dqueue(); } else toast(r.summary || what); };

/* ───────────────────────── Director ───────────────────────── */
const D = { film: null, scene: null, tab: 'scene', data: null, shot: null, raw: false };
const root = $('#directorRoot');
window.directorEnter = async () => { if (D.films) return; root.innerHTML = '<div class="empty">Reading the films…</div>';
  try { D.films = (await api('/api/films')).films.filter(f => !f.old_format); } catch (e) { root.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  if (!D.films.length) { root.innerHTML = '<div class="empty">No film with a bible yet. An AI can start one through the ultron-director MCP server (call guide first).</div>'; return; }
  D.film = D.films[0].name; D.scene = D.films[0].scenes[0] || null; D.tab = D.scene ? 'scene' : 'bible'; draw(); load(); };
function head() { const f = D.films.find(x => x.name === D.film);
  return `<div class="row" style="margin-bottom:16px"><div class="chips">${D.films.map(x => `<button class="chip${x.name === D.film ? ' on' : ''}" data-film="${esc(x.name)}">${esc(x.name)}</button>`).join('')}</div>
    <div class="grow"></div><div class="chips"><button class="chip${D.tab === 'bible' ? ' on' : ''}" data-tab="bible">Bible</button>${f.scenes.map(s => `<button class="chip${D.tab === 'scene' && D.scene === s ? ' on' : ''}" data-scene="${esc(s)}">${esc(s.replace(/_/g, ' '))}</button>`).join('')}</div></div>`; }
function draw() { root.innerHTML = head() + '<div id="dBody"><div class="empty">Asking the watchers…</div></div>'; }
async function load() { try { D.data = D.tab === 'bible' ? await api(`/api/film/${D.film}/bible`) : await api(`/api/film/${D.film}/scene/${D.scene}`); } catch (e) { $('#dBody').innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  if (D.tab === 'scene' && D.data.look_at && D.data.look_at[0]) D.data._dir = D.data.look_at[0].split('/sheets/')[0];      // the scene folder, from a path the report carries
  D.tab === 'bible' ? bible() : scene(); }
root.addEventListener('click', async e => { const t = e.target.closest('[data-film],[data-tab],[data-scene],[data-shot],[data-do],[data-zoom],[data-raw]'); if (!t) return;
  if (t.dataset.film) { D.film = t.dataset.film; const f = D.films.find(x => x.name === D.film); D.scene = f.scenes[0] || null; D.tab = D.scene ? 'scene' : 'bible'; D.shot = null; draw(); load(); }
  else if (t.dataset.tab) { D.tab = 'bible'; draw(); load(); }
  else if (t.dataset.scene) { D.tab = 'scene'; D.scene = t.dataset.scene; D.shot = null; draw(); load(); }
  else if (t.dataset.shot) { D.shot = t.dataset.shot; scene(); shotDetail(); }
  else if (t.dataset.zoom) openLb({ url: t.dataset.zoom, kind: t.dataset.kind || 'image', prompt: t.dataset.cap || '', local: true })
  else if (t.dataset.raw) { D.raw = !D.raw; D.tab === 'bible' ? bible() : scene(); }
  else if (t.dataset.do) { const a = t.dataset.do; t.disabled = true;
    try { const body = a === 'assemble' ? { tag: t.dataset.edit || 'cut', edit: t.dataset.edit || '' } : a === 'takes' && D.shot && t.dataset.one ? { shots: [D.shot] } : {};
      const r = await J(`/api/film/${D.film}/scene/${D.scene}/do/${a}`, body);
      if (a === 'gate') { toast(r.summary); } else started(r, { stills: 'Stills', takes: 'Takes', sheet: 'Review sheet', assemble: 'Edit' }[a], () => { if (D.tab === 'scene') load(); toast('Film job finished'); }); }
    catch (err) { toast(err.message); } t.disabled = false; } });

function bible() { const b = D.data; const lock = b.locked ? `<span class="tag ok">Locked</span>` : `<span class="tag bad">Not locked</span>`;
  const appr = b.approved_by ? `<span class="tag ok">Approved by ${esc(b.approved_by)}</span>` : `<span class="tag warn">Waiting for a person's approval</span>`;
  $('#dBody').innerHTML = `<div class="dgrid">
    <div class="card pd"><div class="row"><h3 class="h2">Character bible</h3>${lock}${appr}<div class="grow"></div><button class="btn sm" data-raw="1">${D.raw ? 'Hide' : 'Show'} machine report</button></div>
      <p class="sub" style="margin:8px 0 0">${esc(b.summary)}. Every scene still is an edit of these masters, and every face is measured against them. Closest look-alikes in the cast score ${Math.max(...Object.values(b.look_alikes || { x: 0 })).toFixed(2)}; a still needs ${b.thresholds.still_id}, a close-up take ${b.thresholds.id_close}.</p>
      ${b.problems.length ? `<div class="says">${b.problems.map(p => `<div class="p">${esc(p)}</div>`).join('')}</div>` : ''}</div>
    ${D.raw ? `<pre class="raw">${esc(JSON.stringify(b, null, 1))}</pre>` : ''}
    <div class="chars">${Object.entries(b.characters).map(([id, c]) => `<div class="card chr"><img loading="lazy" src="${ff(c.sheet)}" data-zoom="${ff(c.sheet)}" data-cap="${esc(id)} master sheet">
      <div class="pd"><div class="row"><b style="font:700 15px 'Inter Tight'">${esc(id)}</b><span class="sub">${esc(c.name || '')}</span></div><p class="sub" style="margin:6px 0 10px">${esc(c.look || '')}</p>
      <div class="chips">${Object.entries(c.costumes).map(([k, v]) => `<span class="tag ${v.score >= b.thresholds.still_id ? 'ok' : 'warn'}" title="${esc(v.desc)}">${esc(k)} ${Number(v.score).toFixed(2)}${v.cutout ? ' · cut-out' : ''}</span>`).join('')}</div>
      ${c.failed_masters.length ? `<p class="sub" style="margin:10px 0 0;color:var(--warn)">Left out of the gallery: ${esc(c.failed_masters.join(', '))}</p>` : ''}</div></div>`).join('')}</div></div>`; }

function scene() { const s = D.data; const order = {}; Object.keys(s.edits || { main: [] }).forEach(k => order[k] = s.joins.filter(j => (j.edit || 'main') === k));
  const byId = Object.fromEntries(s.shots.map(x => [x.shot, x]));
  const lane = (name, js) => { const ids = (s.edits && s.edits[name]) || s.shots.map(x => x.shot);
    return `<div class="row" style="margin:14px 0 8px"><b style="font:700 13.5px 'Inter Tight'">${name === 'main' ? 'Main edit' : esc(name.replace(/_/g, ' '))}</b><span class="sub">${ids.length} shots · ${js.filter(j => /continuous/.test(j.type)).length} invisible joins · ${js.filter(j => j.verdict === 'bad').length} bad</span></div>
     <div class="tl">${ids.map((id, i) => { const x = byId[id] || { shot: id, status: 'missing' }; const j = js[i]; const idv = Object.values(x.identity || {}).find(v => v && 'p20' in v);
       const st = x.status === 'accepted' ? (x.problems && x.problems.length ? 'warn' : 'ok') : 'bad';
       return `<div class="shot${D.shot === id ? ' sel' : ''}" data-shot="${esc(id)}"><div class="th" style="background:#000 ${x.status === 'accepted' ? `url('${ff(`${s._dir}/sheets/${id}_take.jpg`)}') -239px -154px / 955px auto no-repeat` : ''}"><span class="tag ${st}">${esc(x.status)}</span><span class="k">${esc(x.kind || '')}</span></div>
         <div class="bd"><b>${esc(id)}</b>${idv ? `<div class="bar" title="identity ${idv.p20} against the master, needs ${idv.need}"><i class="${idv.p20 < idv.need ? 'low' : ''}" style="width:${Math.min(100, idv.p20 * 100)}%"></i><u style="left:${idv.need * 100}%"></u></div><span class="mono">identity ${idv.p20.toFixed(2)} / ${idv.need.toFixed(2)}</span>` : `<span class="mono">identity by eye</span>`}</div></div>` +
         (j ? `<div class="join ${j.verdict === 'bad' ? 'bad' : j.verdict === 'check' ? 'chk' : /continuous/.test(j.type) ? 'cont' : 'cut'}" title="${esc(j.why)}"><div class="ln"></div>${esc(j.type)}</div>` : ''); }).join('')}</div>`; };
  const finals = (s.final || []).filter(f => /1080p\.mp4$/.test(f));
  $('#dBody').innerHTML = `<div class="dgrid">
    <div class="card pd"><div class="row"><h3 class="h2">${esc(s.title || s.scene)}</h3><span class="tag ${s.gate.open ? 'ok' : 'bad'}">Gate ${s.gate.open ? 'open' : 'closed'}</span><div class="grow"></div>
        <button class="btn sm" data-do="stills">Build stills</button><button class="btn sm" data-do="takes">Render takes</button><button class="btn sm" data-do="sheet">Review sheet</button>
        <button class="btn sm pri" data-do="assemble" ${s.gate.open ? '' : 'disabled'}>Cut the scene</button><button class="btn sm" data-raw="1">${D.raw ? 'Hide' : 'Show'} machine report</button></div>
      <p class="sub" style="margin:8px 0 0">${esc(s.summary)} · cast ${esc(Object.entries(s.cast).map(([k, v]) => k + ' in ' + v).join(', '))} · ${esc(s.location || '')}</p>
      <div class="says">${s.problems.map(p => `<div class="p">${esc(p)}</div>`).join('')}${(s.gate.open ? [] : s.gate.problems).slice(0, 6).map(p => `<div class="p">${esc(p)}</div>`).join('')}${s.next_actions.slice(0, 5).map(p => `<div class="n">next: ${esc(p)}</div>`).join('')}
        ${!s.problems.length && s.gate.open ? '<div style="border-color:rgba(74,222,128,.35);color:#bbf7d0">The watchers report no problems: every shot matches its master, every join is continuous or a clean cut.</div>' : ''}</div></div>
    ${D.raw ? `<pre class="raw">${esc(JSON.stringify(s, null, 1))}</pre>` : ''}
    <div class="card pd"><div class="row"><h3 class="h2">Shots and joins</h3><span class="sub">green line = no visible cut · slash = a real cut · red = fix needed</span><div class="grow"></div>
      <button class="btn sm" data-zoom="${ff(`${s._dir}/sheets/${s.scene}_scene.jpg`)}" data-cap="Scene review sheet">Open review sheet</button></div>
      ${Object.entries(order).map(([n, js]) => lane(n, js)).join('') || lane('main', [])}</div>
    <div id="shotBox"></div>
    ${finals.length ? `<div class="card pd"><h3 class="h2" style="margin-bottom:12px">Cuts</h3><div class="chars">${finals.map(f => `<div><video src="${ff(f)}" controls preload="metadata" style="width:100%;border-radius:12px;background:#000"></video><div class="mono" style="margin-top:6px">${esc(f.split('/').pop())}</div></div>`).join('')}</div>
       ${Object.keys(order).filter(k => k !== 'main').map(k => `<button class="btn sm" style="margin-top:12px" data-do="assemble" data-edit="${esc(k)}" ${s.gate.open ? '' : 'disabled'}>Cut “${esc(k.replace(/_/g, ' '))}”</button>`).join(' ')}</div>` : ''}</div>`;
  if (D.shot) shotDetail(); }
async function shotDetail() { const box = $('#shotBox'); if (!box) return; box.innerHTML = '<div class="card pd"><div class="empty">Reading the shot…</div></div>';
  let x; try { x = await api(`/api/film/${D.film}/scene/${D.scene}/shot/${D.shot}`); } catch (e) { box.innerHTML = `<div class="card pd">${esc(e.message)}</div>`; return; }
  const ids = Object.entries(x.identity || {}).map(([c, v]) => 'p20' in v ? `<span>${esc(c)}</span><div><div class="bar"><i class="${v.p20 < v.need ? 'low' : ''}" style="width:${Math.min(100, v.p20 * 100)}%"></i><u style="left:${v.need * 100}%"></u></div><span class="mono">${v.p20} against the master · needs ${v.need} · lowest frame ${v.min} · ${v.margin} clear of the rest of the cast</span></div>`
    : `<span>${esc(c)}</span><span class="mono">face too small or turned away in this shot: judged by eye on the sheet</span>`).join('');
  box.innerHTML = `<div class="card pd"><div class="row" style="margin-bottom:12px"><h3 class="h2">${esc(x.shot)}</h3><span class="tag ${x.status === 'accepted' ? 'ok' : 'bad'}">${esc(x.status)}</span><span class="tag">${esc(x.kind)}</span><div class="grow"></div>
      <button class="btn sm" data-do="takes" data-one="1">Re-render this shot</button></div>
    <div class="detail"><div>${x.take ? `<video src="${ff(x.take)}" controls loop preload="metadata" style="width:100%;border-radius:12px;background:#000"></video>` : '<div class="empty">No accepted take</div>'}
        <div class="row" style="margin-top:10px">${Object.values(x.stills).map(s => `<img src="${ff(s.file)}" data-zoom="${ff(s.file)}" data-cap="${esc(s.name)}" style="width:150px;border-radius:9px;border:1px solid var(--line);cursor:zoom-in" onerror="this.remove()">`).join('')}
          ${x.take ? `<button class="btn sm" data-zoom="${ff(x.look_at[0])}" data-cap="${esc(x.shot)} take sheet">12-frame sheet</button>` : ''}</div></div>
      <div><div class="kv">${ids}${x.motion ? `<span>Motion</span><span class="mono">mean ${x.motion.mean} · peak ${x.motion.peak}</span>` : ''}${x.words ? `<span>Words</span><span class="mono">${esc(x.words.heard || '')} (${x.words.match})</span>` : ''}
          <span>Takes tried</span><span class="mono">${x.takes_tried.length} · ${x.takes_tried.filter(t => !t.ok).length} rejected</span></div>
        <div class="says">${x.takes_tried.filter(t => !t.ok).slice(0, 4).map(t => `<div class="p">${esc(t.clip)}: ${esc((t.fails || []).join('; '))}</div>`).join('')}${x.problems.map(p => `<div class="p">${esc(p)}</div>`).join('')}${(x.must_see || []).map(m => `<div>must see: ${esc(m)}</div>`).join('')}</div></div></div></div>`; }

/* ───────────────────────── Creator tools ───────────────────────── */
const TOOLS = [
  ['reel', '♪', 'Beat-synced reel', 'Cut clips and photos to the beat of a song, 9:16 by default, with a title and word captions.'],
  ['captions', '❝', 'Auto captions', 'Word-by-word captions from the video\'s own speech. Hindi and English.'],
  ['thumbnail', '▣', 'Thumbnail or poster', 'Real typography over a picture. Put *stars* around the words to highlight.'],
  ['carousel', '❏', 'Carousel', 'A swipe carousel, 1080 x 1350, cover plus numbered slides.'],
  ['ads', '◈', 'Ad variations', 'One product photo placed in several scenes with headline and call to action.'],
  ['dub', '◉', 'Dub and translate', 'Transcribe, translate, voice and optionally lip-sync into another language.'],
  ['enhance', '⬈', 'Upscale and smooth', '2x resolution and more frames per second.'],
  ['restyle', '✺', 'Restyle', 'Play a clip again in a new visual style.']];
const C = { tool: null, v: {} }; const croot = $('#creatorRoot');
window.creatorEnter = () => { if (!croot.innerHTML) home(); };
function home() { C.tool = null; C.v = {}; croot.innerHTML = `<div class="tools">${TOOLS.map(([k, ic, n, d]) => `<div class="card tool" data-tool="${k}"><div class="ic">${ic}</div><b>${n}</b><p>${d}</p></div>`).join('')}</div>`; }
const chipsRow = (key, opts, cur) => `<div class="chips" data-cv="${key}">${opts.map(([v, l]) => `<button class="chip${String(v) === String(cur) ? ' on' : ''}" data-v="${v}">${l}</button>`).join('')}</div>`;
const pickRow = (key, label, kind, multi) => `<div class="lbl">${label}</div><button class="btn" data-pick="${key}" data-kind="${kind}" ${multi ? 'data-multi="1"' : ''}>Choose from library</button><div class="picked" id="pk_${key}"></div>`;
function form(k) { C.tool = k; const v = C.v = { aspect: '9:16', seconds: 20, shot: 1.6, captions: '', lang: 'hi', style: 'pop', size: 'youtube', pos: 'left', n: 4, ratio: '4:5', to: 'en', voice: 'default', scale: 2, fps: 48, from: 'hi' }; const T = TOOLS.find(t => t[0] === k);
  const F = { reel: pickRow('clips', 'Clips and photos, in order', 'all', 1) + pickRow('music', 'Song', 'audio') + `<div class="lbl">Shape</div>` + chipsRow('aspect', [['9:16', 'Reel 9:16'], ['1:1', 'Square'], ['4:5', 'Portrait 4:5'], ['16:9', 'Wide']], v.aspect)
      + `<div class="lbl">Length</div>` + chipsRow('seconds', [[10, '10 s'], [20, '20 s'], [30, '30 s'], [45, '45 s']], v.seconds) + `<div class="lbl">Pace</div>` + chipsRow('shot', [[0.9, 'Fast'], [1.6, 'Medium'], [2.6, 'Slow']], v.shot)
      + `<div class="lbl">Title (optional)</div><input class="inp" data-cf="title">` + `<div class="lbl">Captions</div>` + chipsRow('captions', [['', 'None'], ['pop', 'Pop'], ['karaoke', 'Karaoke'], ['clean', 'Clean']], v.captions),
    captions: pickRow('video', 'Video', 'video') + `<div class="lbl">Language spoken</div>` + chipsRow('lang', [['hi', 'Hindi'], ['en', 'English']], v.lang) + `<div class="lbl">Style</div>` + chipsRow('style', [['pop', 'Pop'], ['karaoke', 'Karaoke'], ['clean', 'Clean']], v.style),
    thumbnail: pickRow('image', 'Picture', 'image') + `<div class="lbl">Title · *stars* highlight</div><input class="inp" data-cf="title" placeholder="She is *not* your bride"><div class="lbl">Second line (optional)</div><input class="inp" data-cf="sub">`
      + `<div class="lbl">Size</div>` + chipsRow('size', [['youtube', 'YouTube 16:9'], ['poster', 'Poster 2:3'], ['portrait', 'Portrait 4:5'], ['square', 'Square'], ['story', 'Story']], v.size) + `<div class="lbl">Words go</div>` + chipsRow('pos', [['left', 'Left'], ['right', 'Right'], ['center', 'Centre'], ['bottom', 'Bottom'], ['top', 'Top']], v.pos),
    carousel: pickRow('image', 'Cover picture', 'image') + `<div class="lbl">Slides · one per line, "Title | body text"</div><textarea class="small" data-cf="slides" style="min-height:150px" placeholder="5 rules for *horror* that works | From the rebuild\nLock the *face* first | One master sheet per character"></textarea><div class="lbl">Handle (optional)</div><input class="inp" data-cf="brand" placeholder="@yourname">`,
    ads: pickRow('image', 'Product photo', 'image') + `<div class="lbl">Product name</div><input class="inp" data-cf="name"><div class="lbl">Headline · *stars* highlight</div><input class="inp" data-cf="headline" placeholder="Wear the *night*"><div class="lbl">Button text</div><input class="inp" data-cf="cta" placeholder="Shop now">`
      + `<div class="lbl">Shape</div>` + chipsRow('ratio', [['4:5', 'Portrait 4:5'], ['9:16', 'Story 9:16'], ['1:1', 'Square'], ['16:9', 'Wide']], v.ratio) + `<div class="lbl">How many scenes</div>` + chipsRow('n', [[3, '3'], [4, '4'], [6, '6'], [10, '10']], v.n),
    dub: pickRow('video', 'Video to dub', 'video') + `<div class="lbl">Spoken language</div>` + chipsRow('from', [['hi', 'Hindi'], ['en', 'English']], v.from) + `<div class="lbl">Dub into</div>` + chipsRow('to', [['en', 'English'], ['hi', 'Hindi'], ['es', 'Spanish'], ['fr', 'French']], v.to)
      + `<div class="lbl">Voice</div>` + chipsRow('voice', [['default', 'Studio voice'], ['clone', 'Copy the speaker (your own footage only)']], v.voice) + `<label class="toggle" style="margin-top:14px"><input type="checkbox" data-cf="lipsync"><span class="sw"></span>Lip-sync the mouth (slow)</label><div id="segs"></div>`,
    enhance: pickRow('video', 'Video', 'video') + `<div class="lbl">Resolution</div>` + chipsRow('scale', [[1, 'Keep'], [2, '2x']], v.scale) + `<div class="lbl">Frames per second</div>` + chipsRow('fps', [[24, 'Keep 24'], [48, '48'], [60, '60']], v.fps) + `<p class="sub" style="margin-top:12px">Plain ffmpeg sharpening and motion interpolation unless the AI upscalers are installed. It smooths and sharpens; it does not invent detail.</p>`,
    restyle: pickRow('video', 'Video', 'video') + `<div class="lbl">New style</div><input class="inp" data-cf="style" placeholder="hand-painted watercolour animation"><div class="lbl">What happens in the shot</div><textarea class="small" data-cf="action"></textarea>` }[k];
  croot.innerHTML = `<div class="row" style="margin-bottom:14px"><button class="btn sm" data-home="1">← All tools</button><h3 class="h2">${T[2]}</h3><span class="sub">${T[3]}</span></div><div class="card pd form">${F}
    <div class="row" style="margin-top:20px"><button class="btn pri" data-run="${k}">${k === 'dub' ? 'Transcribe' : 'Make it'}</button><span class="sub" id="cmsg"></span></div><div class="picked" id="cout"></div></div>`; }
croot.addEventListener('click', async e => { const t = e.target.closest('[data-tool],[data-home],[data-pick],[data-run],.chip'); if (!t) return;
  if (t.dataset.tool) return form(t.dataset.tool); if (t.dataset.home) return home();
  if (t.classList.contains('chip') && t.parentElement.dataset.cv) { C.v[t.parentElement.dataset.cv] = t.dataset.v; t.parentElement.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', c === t)); return; }
  if (t.dataset.pick) { const key = t.dataset.pick, kind = t.dataset.kind; const r = await pickMedia({ kind, multiple: !!t.dataset.multi }); if (!r || (Array.isArray(r) && !r.length)) return; C.v[key] = r;
    $('#pk_' + key).innerHTML = [].concat(r).map(u => /\.(mp4|mov)$/i.test(u) ? `<video src="${esc(u)}#t=0.5" muted preload="metadata"></video>` : /\.(wav|mp3)$/i.test(u) ? `<div class="aud">♫ ${esc(u.split('/').pop().slice(16, 60))}</div>` : `<img src="${esc(u)}">`).join(''); return; }
  if (t.dataset.run) { const k = t.dataset.run, v = C.v; croot.querySelectorAll('[data-cf]').forEach(i => v[i.dataset.cf] = i.type === 'checkbox' ? i.checked : i.value.trim()); const msg = $('#cmsg'); t.disabled = true;
    const show = urls => { $('#cout').innerHTML = urls.map(u => /\.mp4$/i.test(u) ? `<video src="${esc(u)}" controls style="width:220px;height:auto"></video>` : `<img src="${esc(u)}" style="width:150px;height:auto;cursor:zoom-in" onclick="openLb({url:'${esc(u)}',kind:'image'})">`).join(''); loadGallery(true); };
    try {
      if (k === 'reel') { if (!v.clips || !v.music) throw new Error('Choose the clips and a song'); started(await J('/api/creator/reel', { clips: v.clips, music: v.music, aspect: v.aspect, seconds: +v.seconds, shot: +v.shot, title: v.title, captions: v.captions, lang: v.lang }), 'Reel', () => { toast('Reel finished · in your library'); loadGallery(true); }); }
      else if (k === 'captions') { if (!v.video) throw new Error('Choose a video'); started(await J('/api/creator/captions', { video: v.video, lang: v.lang, style: v.style }), 'Captions', () => loadGallery(true)); }
      else if (k === 'thumbnail') { if (!v.title) throw new Error('Write the title'); msg.textContent = 'Setting the type…'; const r = await J('/api/creator/thumbnail', { image: v.image, title: v.title, sub: v.sub, size: v.size, pos: v.pos }); msg.textContent = 'Done · saved to your library'; show([r.url]); }
      else if (k === 'carousel') { const slides = (v.slides || '').split('\n').map(l => l.trim()).filter(Boolean).map(l => ({ title: l.split('|')[0].trim(), body: (l.split('|')[1] || '').trim() })); if (!slides.length) throw new Error('Write at least one slide');
        msg.textContent = 'Building slides…'; const r = await J('/api/creator/carousel', { slides, image: v.image, brand: v.brand }); msg.textContent = `Done · ${r.urls.length} slides in your library`; show(r.urls); }
      else if (k === 'ads') { if (!v.image) throw new Error('Choose the product photo'); const r = await J('/api/creator/ads', { image: v.image, name: v.name, headline: v.headline, cta: v.cta, aspect: v.ratio, n: +v.n });
        started(r, 'Ad variations', async () => { const c = await J('/api/creator/collect', { dir: r.collect }); show(c.urls); toast('Ads finished · check no label was invented on the product'); }); }
      else if (k === 'enhance') { if (!v.video) throw new Error('Choose a video'); started(await J('/api/creator/enhance', { video: v.video, scale: +v.scale, fps: +v.fps }), 'Upscale', () => loadGallery(true)); }
      else if (k === 'restyle') { if (!v.video || !v.style) throw new Error('Choose a video and name the style'); started(await J('/api/creator/restyle', { video: v.video, style: v.style, action: v.action }), 'Restyle', () => loadGallery(true)); }
      else if (k === 'dub') { if (!v.video) throw new Error('Choose a video');
        if (!v._segs) { msg.textContent = 'Listening…'; const r = await J('/api/creator/dub_transcribe', { video: v.video, from: v.from }); v._segs = r.segments; msg.textContent = `${r.segments.length} lines. Write each one in the new language, then press Dub.`;
          $('#segs').innerHTML = r.segments.map((s, i) => `<div class="seg"><span>${s.start.toFixed(1)}–${s.end.toFixed(1)}s</span><div class="inp" style="background:var(--s2)">${esc(s.text)}</div><input class="inp" data-seg="${i}" placeholder="translation"></div>`).join(''); t.textContent = 'Dub'; }
        else { croot.querySelectorAll('[data-seg]').forEach(i => v._segs[+i.dataset.seg].out = i.value.trim()); if (v._segs.some(s => !s.out)) throw new Error('Fill in every line');
          const r = await J('/api/creator/dub_render', { video: v.video, segments: v._segs, to: v.to, voice: v.voice, lipsync: !!v.lipsync }); started(r, 'Dub', async () => { const c = await J('/api/creator/collect', { dir: r.collect }); show(c.urls); }); } }
    } catch (err) { toast(err.message); msg.textContent = ''; } t.disabled = false; } });

window.dqueue();
// the page may have opened straight on one of these pages (the main script ran before this file loaded)
if (typeof page !== 'undefined') { if (page === 'director') window.directorEnter(); if (page === 'creator') window.creatorEnter(); }
})();
