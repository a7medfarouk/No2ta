"""Build data/processed/review/review.html from the review/*.tsv files.

    python scripts/make_review_page.py

One page, a tab per file, Franco and Arabic side by side, and buttons to mark
each pair. Marks stay in the browser; "Copy results" gives a CSV to paste.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[1] / "data" / "processed" / "review"

FILES = [
    ("kept_split", "Kept", "Cut into sentences",
     "A line had several sentences on both sides, so we cut it into separate sentence pairs.",
     "Is each Franco sentence paired with its own Arabic sentence, not its neighbour's?"),
    ("kept_single", "Kept", "One-sentence lines",
     "A line that was one sentence on each side, kept as it was.",
     "These should almost all be fine. They are the baseline to compare the others with."),
    ("kept_whole", "Kept", "Kept as whole lines",
     "The two sides had a different number of sentences, so we kept the whole line as one pair.",
     "Do the two sides still say the same thing?"),
    ("dropped_bad_ratio", "Dropped", "Odd length ratio",
     "One side was much longer than the other, so we guessed it was a wrong pair and threw it away.",
     "Were they really wrong? OK here means we threw away a good pair (e.g. H. → إتش.)."),
    ("dropped_too_long", "Dropped", "Over 384 characters",
     "The piece was longer than 384 characters, too long for the model, so we threw it away.",
     "Nothing to fix. It shows what we lose; mark whether the pair itself was correct."),
    ("dropped_truncated", "Dropped", "Cut-off last lines",
     "The last line of a long document whose Franco stops in the middle. We threw it away.",
     "Does the Franco stop early compared to the Arabic? If so, mark Wrong pair: dropping it was right."),
    ("recoverable", "Idea dropped", "Merged-lines idea",
     "Pairs we could have rescued from documents with mismatched line counts. We decided not to use them.",
     "Optional. Many wrong pairs here confirm the decision."),
]


def load_claude_marks() -> dict:
    """Claude's verdict + reason per (file, row), if review/claude_marks.csv exists."""
    path = REVIEW / "claude_marks.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as fh:
        return {(r["file"], int(r["row"])): (r["verdict"], r["reason"]) for r in csv.DictReader(fh)}


def load(key: str, claude: dict) -> list[dict]:
    rows = []
    with open(REVIEW / f"{key}.tsv", encoding="utf-8") as fh:
        next(fh)  # header
        for n, line in enumerate(fh, 1):
            doc_id, franco, arabic = line.rstrip("\n").split("\t")
            row = {"id": doc_id, "f": franco, "a": arabic}
            if (key, n) in claude:
                row["c"], row["cr"] = claude[(key, n)]
            rows.append(row)
    return rows


def main() -> None:
    claude = load_claude_marks()
    data = [{"key": k, "group": g, "title": t, "what": w, "check": c, "rows": load(k, claude)}
            for k, g, t, w, c in FILES]
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", payload)
    out = REVIEW / "review.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({len(html):,} characters, {sum(len(d['rows']) for d in data)} pairs)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>No2ta pair review</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600&family=Noto+Naskh+Arabic:wght@400;600&display=swap" rel="stylesheet">
<style>
/* VOICE: a calm, exact working tool for checking data, no decoration.
   IDEA: an engineering datasheet: one cobalt title strip, dense ruled panels.
   PICTURE: the review list itself, Franco beside Arabic, is the picture.
   COLOUR and TYPE: cobalt strip, white ground, black ink, pale blue zones; Space Grotesk titles, Inter body, Noto Naskh Arabic.
   LAYOUT: strip, tabs, the file's explainer and tally, then the pairs; a results table at the end. */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0a0d18);--ink:light-dark(#111318,#e8ebf5);--soft:light-dark(#5b6170,#9aa3b8);--zone:light-dark(#eef2ff,#141a2e);--rule:light-dark(#d9deea,#262e45);--cobalt:light-dark(#1240e0,#6d8bff);--ok:light-dark(#137a3d,#4cc27e);--bad:light-dark(#c0272d,#ff6b6b);--noise:light-dark(#a35b00,#f0a640)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
.strip{background:var(--cobalt);color:#fff;padding:22px max(5vw,16px) 18px}
.strip h1{font:600 clamp(26px,4vw,40px)/1.05 'Space Grotesk',Inter,sans-serif;margin:0 0 6px;text-wrap:balance}
.strip p{margin:0;max-width:70ch;opacity:.92}
.band{padding:20px max(5vw,16px);max-width:1240px;margin:0 auto}
.tabs{display:flex;gap:6px;overflow-x:auto;padding-bottom:4px}
.tab{flex:none;min-height:44px;padding:8px 14px;border:1px solid var(--rule);border-radius:8px;background:none;color:var(--ink);font:500 14px Inter,sans-serif;cursor:pointer;text-align:left}
.tab small{display:block;color:var(--soft);font-weight:400;font-size:13px}
.tab[aria-selected=true]{border-color:var(--cobalt);box-shadow:inset 0 0 0 1px var(--cobalt);background:var(--zone)}
.tab:focus-visible,.mark:focus-visible,.btn:focus-visible{outline:2px solid var(--cobalt);outline-offset:2px}
.info{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:16px;background:var(--zone);border-radius:10px;padding:16px 18px;margin-top:14px}
.info h2{font:600 22px/1.15 'Space Grotesk',Inter,sans-serif;margin:0 0 6px}
.info p{margin:0 0 4px}.info .check{font-weight:500}
.tally{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;align-content:start}
.tally div{background:var(--bg);border-radius:8px;padding:8px 10px;text-align:right}
.tally b{display:block;font:600 22px 'Space Grotesk',Inter,sans-serif}.tally span{font-size:13px;color:var(--soft)}
.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0 4px;font-size:14px;color:var(--soft)}
.tools label{display:flex;gap:6px;align-items:center;cursor:pointer}
.row{border-top:1px solid var(--rule);padding:14px 0}
.rhead{display:flex;justify-content:space-between;gap:12px;font-size:13px;color:var(--soft);margin-bottom:6px}
.rhead b{color:var(--ink)}
.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}
.pair p{margin:0;padding:10px 12px;border-radius:8px;background:var(--zone);overflow-wrap:anywhere}
.fr{font-size:15px}
.ar{font:18px/1.7 'Noto Naskh Arabic','Segoe UI',serif;text-align:right}
.marks{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.mark{min-height:44px;padding:8px 16px;border:1px solid var(--rule);border-radius:8px;background:none;color:var(--ink);font:500 15px Inter,sans-serif;cursor:pointer}
.mark[aria-pressed=true][data-v=ok]{background:var(--ok);border-color:var(--ok);color:#fff}
.mark[aria-pressed=true][data-v=wrong]{background:var(--bad);border-color:var(--bad);color:#fff}
.mark[aria-pressed=true][data-v=noise]{background:var(--noise);border-color:var(--noise);color:#fff}
.marks{align-items:flex-start}
.claude{margin-left:auto;max-width:min(100%,460px);padding:8px 12px;border-radius:8px;border:1px dashed var(--rule);font-size:14px;line-height:1.4}
.claude b{font-weight:600}.claude .who{color:var(--soft)}
.claude.agree{border:1px solid var(--ok)}.claude.differ{border:1px solid var(--noise)}
.claude .tag{display:inline-block;margin-left:6px;font-size:12px;font-weight:600;padding:1px 7px;border-radius:99px}
.claude.agree .tag{background:var(--ok);color:#fff}.claude.differ .tag{background:var(--noise);color:#fff}
.v-ok{color:var(--ok)}.v-wrong{color:var(--bad)}.v-noise{color:var(--noise)}
@media(max-width:760px){.claude{margin-left:0;max-width:100%;flex-basis:100%}}
.btn{min-height:44px;padding:8px 16px;border-radius:8px;border:1px solid var(--cobalt);background:var(--cobalt);color:#fff;font:500 15px Inter,sans-serif;cursor:pointer}
.btn.ghost{background:none;color:var(--cobalt)}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:8px 10px;border-bottom:1px solid var(--rule);text-align:right}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--soft);font-size:13px}
h3{font:600 22px/1.15 'Space Grotesk',Inter,sans-serif;margin:8px 0 6px}
.note{color:var(--soft);font-size:14px;margin:6px 0 0}
textarea{width:100%;min-height:140px;margin-top:10px;font:13px/1.4 ui-monospace,monospace;background:var(--zone);color:var(--ink);border:1px solid var(--rule);border-radius:8px;padding:10px}
.empty{padding:24px 0;color:var(--soft)}
@media(max-width:760px){.info,.pair{grid-template-columns:minmax(0,1fr)}.tally{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:600px){table{font-size:13px}}
</style></head><body>
<header class="strip">
<h1>Does the Franco say the same thing as the Arabic?</h1>
<p>350 random pairs from the training data, 50 per file. Mark each one: <b>OK</b> (same meaning), <b>Wrong pair</b> (different sentences), or <b>Noise</b> (partly matches, reworded into formal Arabic, or Franco already in Arabic letters). Click a mark again to clear it. After you mark a pair, Claude's mark and a one-line reason appear beside your buttons.</p>
</header>
<main class="band">
<nav class="tabs" id="tabs" role="tablist" aria-label="Review files"></nav>
<section class="info" id="info"></section>
<div class="tools"><label><input type="checkbox" id="onlyOpen"> Show unmarked only</label><label><input type="checkbox" id="showClaude"> Show Claude's marks before I mark</label><span id="progress"></span></div>
<section id="rows"></section>
<h3>Results</h3>
<p class="note">Kept files: more than about 5% wrong pairs means we tighten the cutting rules. Dropped files: many OK means we threw away good data and should loosen the limits. Marks are saved in this browser only, so copy your results and share them with the team.</p>
<div class="scroll"><table id="summary"></table></div>
<div class="tools"><button class="btn" id="copy">Copy results as CSV</button><button class="btn ghost" id="clear">Clear marks for this file</button><span id="msg" role="status"></span></div>
<div id="fallback"></div>
<p class="note">Suggested split for four people: (1) Cut into sentences · (2) Kept as whole lines + One-sentence lines · (3) Odd length ratio + Cut-off last lines · (4) Over 384 characters + Merged-lines idea.</p>
</main>
<script>
{
const DATA = __DATA__;
const KEY = 'no2ta-review-v1';
const LABEL = {ok:'OK', wrong:'Wrong pair', noise:'Noise'};
let marks = {};
try { marks = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { marks = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {} };
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const slug = k => k.replace(/_/g, '-');
const byHash = () => DATA.find(d => slug(d.key) === location.hash.slice(1)) || DATA[0];
let cur = byHash();
const tabsEl = document.getElementById('tabs'), infoEl = document.getElementById('info'), rowsEl = document.getElementById('rows');
const onlyOpen = document.getElementById('onlyOpen'), showClaude = document.getElementById('showClaude'), msg = document.getElementById('msg');
try { showClaude.checked = localStorage.getItem(KEY + '-show') === '1'; } catch (e) {}
const claudeNote = (r, mine) => {
  if (!r.c || (!mine && !showClaude.checked)) return '';
  const cls = mine ? (mine === r.c ? 'agree' : 'differ') : '';
  const tag = mine ? `<span class="tag">${mine === r.c ? 'you agree' : 'you differ'}</span>` : '';
  return `<div class="claude ${cls}"><span class="who">Claude:</span> <b class="v-${esc(r.c)}">${esc(LABEL[r.c] || r.c)}</b>${tag}<br>${esc(r.cr)}</div>`;
};

const counts = d => { const m = marks[d.key] || {}; const c = {ok:0, wrong:0, noise:0}; Object.values(m).forEach(v => { if (c[v] !== undefined) c[v]++; }); c.open = d.rows.length - c.ok - c.wrong - c.noise; return c; };

function renderTabs() {
  tabsEl.innerHTML = DATA.map(d => { const c = counts(d); return `<button class="tab" role="tab" aria-selected="${d === cur}" data-k="${esc(d.key)}">${esc(d.title)}<small>${esc(d.group)} · ${d.rows.length - c.open}/${d.rows.length} marked</small></button>`; }).join('');
}
function renderInfo() {
  const c = counts(cur);
  infoEl.innerHTML = `<div><h2>${esc(cur.title)}</h2><p>${esc(cur.what)}</p><p class="check">Check: ${esc(cur.check)}</p></div>
  <div class="tally"><div><b>${c.ok}</b><span>OK</span></div><div><b>${c.wrong}</b><span>Wrong pair</span></div><div><b>${c.noise}</b><span>Noise</span></div><div><b>${c.open}</b><span>Unmarked</span></div></div>`;
  document.getElementById('progress').textContent = `${cur.rows.length - c.open} of ${cur.rows.length} marked in this file`;
}
function renderRows() {
  const m = marks[cur.key] || {};
  const html = cur.rows.map((r, i) => {
    if (onlyOpen.checked && m[i]) return '';
    const ratio = (r.a.length / Math.max(r.f.length, 1)).toFixed(2);
    return `<article class="row" data-i="${i}"><div class="rhead"><span><b>#${i + 1}</b> · document ${esc(r.id)}</span><span>Franco ${r.f.length} · Arabic ${r.a.length} chars · ratio ${ratio}</span></div>
    <div class="pair"><p class="fr" dir="ltr">${esc(r.f)}</p><p class="ar" dir="rtl" lang="ar">${esc(r.a)}</p></div>
    <div class="marks">${['ok','wrong','noise'].map(v => `<button class="mark" data-v="${v}" aria-pressed="${m[i] === v}">${LABEL[v]}</button>`).join('')}${claudeNote(r, m[i])}</div></article>`;
  }).join('');
  rowsEl.innerHTML = html || '<p class="empty">Every pair in this file is marked.</p>';
}
function renderSummary() {
  const rows = DATA.map(d => { const c = counts(d), done = d.rows.length - c.open; const pct = done ? Math.round(100 * c.wrong / done) + '%' : '–';
    const m = marks[d.key] || {}; const both = Object.keys(m).filter(i => d.rows[i] && d.rows[i].c); const same = both.filter(i => m[i] === d.rows[i].c).length;
    const cl = {ok:0, wrong:0, noise:0}; d.rows.forEach(r => { if (cl[r.c] !== undefined) cl[r.c]++; });
    return `<tr><td>${esc(d.title)} <span class="note">(${esc(d.group)})</span></td><td>${c.ok}</td><td>${c.wrong}</td><td>${c.noise}</td><td>${c.open}</td><td>${pct}</td><td>${both.length ? same + ' of ' + both.length : '–'}</td><td>${cl.ok} / ${cl.wrong} / ${cl.noise}</td></tr>`; }).join('');
  document.getElementById('summary').innerHTML = `<thead><tr><th>File</th><th>OK</th><th>Wrong pair</th><th>Noise</th><th>Unmarked</th><th>Wrong % of marked</th><th>Agree with Claude</th><th>Claude OK / Wrong / Noise</th></tr></thead><tbody>${rows}</tbody>`;
}
const renderAll = () => { renderTabs(); renderInfo(); renderRows(); renderSummary(); };

tabsEl.addEventListener('click', e => { const b = e.target.closest('.tab'); if (!b) return; cur = DATA.find(d => d.key === b.dataset.k); location.hash = slug(cur.key); renderAll(); });
window.addEventListener('hashchange', () => { cur = byHash(); renderAll(); });
onlyOpen.addEventListener('change', renderRows);
showClaude.addEventListener('change', () => { try { localStorage.setItem(KEY + '-show', showClaude.checked ? '1' : '0'); } catch (e) {} renderRows(); });
rowsEl.addEventListener('click', e => {
  const b = e.target.closest('.mark'); if (!b) return;
  const i = b.closest('.row').dataset.i, v = b.dataset.v, m = marks[cur.key] = marks[cur.key] || {};
  if (m[i] === v) delete m[i]; else m[i] = v;
  save();
  if (onlyOpen.checked && m[i]) b.closest('.row').remove();
  else {
    const box = b.parentElement;
    box.querySelectorAll('.mark').forEach(x => x.setAttribute('aria-pressed', String(m[i] === x.dataset.v)));
    const old = box.querySelector('.claude'); if (old) old.remove();
    box.insertAdjacentHTML('beforeend', claudeNote(cur.rows[i], m[i]));
  }
  renderTabs(); renderInfo(); renderSummary();
});
document.getElementById('clear').addEventListener('click', () => {
  const b = document.getElementById('clear');
  if (b.dataset.armed !== '1') { b.dataset.armed = '1'; b.textContent = 'Click again to clear this file'; setTimeout(() => { b.dataset.armed = ''; b.textContent = 'Clear marks for this file'; }, 4000); return; }
  delete marks[cur.key]; save(); b.dataset.armed = ''; b.textContent = 'Clear marks for this file'; renderAll();
});
document.getElementById('copy').addEventListener('click', async () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ['file,row,document_id,verdict,claude_verdict'];
  DATA.forEach(d => Object.entries(marks[d.key] || {}).sort((a, b) => a[0] - b[0]).forEach(([i, v]) => lines.push([d.key, +i + 1, d.rows[i].id, v, d.rows[i].c || ''].map(q).join(','))));
  const csv = lines.join('\n');
  try { await navigator.clipboard.writeText(csv); msg.textContent = `Copied ${lines.length - 1} marks.`; document.getElementById('fallback').innerHTML = ''; }
  catch (e) { msg.textContent = 'Copy was blocked here: select the text below and copy it.'; document.getElementById('fallback').innerHTML = `<textarea readonly>${esc(csv)}</textarea>`; const t = document.querySelector('#fallback textarea'); t.focus(); t.select(); }
});
renderAll();
}
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
