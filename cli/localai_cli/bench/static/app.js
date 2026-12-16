// Benchmark page. Plain JavaScript, no libraries. Model output is untrusted:
// it is only ever inserted as text (textContent) or shown in sandboxed iframes
// that load /artifact (served with a CSP sandbox by the Python backend).
"use strict";

const state = { info: null, prompts: {}, runs: [], current: null, poll: null, cmp: null };
const CAT_LABEL = { math: "Math (auto-graded)", time: "Time & dates (auto-graded)", proof: "Proofs (you judge)",
                    visual: "Visual (A/B by you)", speed: "Speed (timed only)" };
const DEFAULT_PICK = { math: true, time: true, proof: false, visual: false, speed: true };

function $(id) { return document.getElementById(id); }
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return n;
}
function fmt(v, digits = 1, unit = "") { return v == null ? "—" : Number(v).toFixed(digits) + unit; }
function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); return n; }

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  let data = {};
  try { data = await r.json(); } catch (e) { /* empty or non-JSON body */ }
  if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

function serverGone() {
  if (state.poll) clearInterval(state.poll);
  document.querySelector("header").style.display = "none";
  document.querySelector("nav").style.display = "none";
  document.querySelector("main").style.display = "none";
  $("closed").style.display = "block";
}

// ------------------------------------------------------------------ tabs --
document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("nav button").forEach(x => x.classList.toggle("on", x === b));
  document.querySelectorAll("section").forEach(s => s.classList.toggle("on", s.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "results") loadRuns();
  if (b.dataset.tab === "compare") prepareCompare();
}));

// ------------------------------------------------------------------- run --
async function loadInfo() {
  let info;
  try { info = await api("/api/info"); } catch (e) { serverGone(); return; }
  state.info = info;
  info.prompts.forEach(p => state.prompts[p.id] = p);
  $("provider").textContent = "Model provider: " + info.provider + (info.models_error ? " — " + info.models_error : "");
  const box = clear($("models"));
  if (!info.models.length) box.append(el("p", { class: "warn" }, "No models are ready. Install an engine and download a model in the terminal UI."));
  for (const m of info.models) {
    box.append(el("label", { class: "chk" }, el("input", { type: "checkbox", value: m.id, "data-model": "" }),
                  el("span", {}, m.id, " ", el("span", { class: "muted" }, m.name !== m.id ? m.name : ""))));
  }
  const picks = clear($("prompt-picks"));
  const cats = [...new Set(info.prompts.map(p => p.category))];
  for (const c of cats) {
    const items = info.prompts.filter(p => p.category === c);
    const all = el("input", { type: "checkbox", checked: DEFAULT_PICK[c] });
    const grid = el("div", { class: "grid" }, items.map(p => el("label", { class: "chk" },
      el("input", { type: "checkbox", value: p.id, "data-prompt": "", checked: DEFAULT_PICK[c] }),
      el("span", {}, p.title))));
    all.addEventListener("change", () => grid.querySelectorAll("input").forEach(i => i.checked = all.checked));
    picks.append(el("div", { class: "row" }, el("label", { class: "chk" }, all, el("b", {}, CAT_LABEL[c] || c))), grid);
  }
  renderPromptList();
  if (info.busy && info.run) watchRun(info.run);
}

$("start-btn").addEventListener("click", async () => {
  const models = [...document.querySelectorAll("[data-model]:checked")].map(i => i.value);
  const prompts = [...document.querySelectorAll("[data-prompt]:checked")].map(i => i.value);
  const max = parseInt($("opt-max").value, 10);
  $("run-msg").textContent = "";
  try {
    const r = await api("/api/run", { models, prompts, options: { reasoning: $("opt-reasoning").value,
                                                                  max_tokens: max > 0 ? max : null } });
    watchRun(r.id);
  } catch (e) { $("run-msg").textContent = e.message; $("run-msg").className = "bad"; }
});
$("cancel-btn").addEventListener("click", () => api("/api/cancel", {}).catch(() => {}));
$("close-btn").addEventListener("click", async () => {
  if (!confirm("Close the benchmark server? A run in progress is cancelled. Results are already saved.")) return;
  try { await api("/api/close", {}); } catch (e) { /* the server may already be gone */ }
  serverGone();
});

function watchRun(id) {
  if (state.poll) clearInterval(state.poll);
  const tick = async () => {
    let run;
    try { run = await api("/api/run?id=" + encodeURIComponent(id)); } catch (e) { serverGone(); return; }
    renderProgress(run);
    const live = run.state === "running";
    $("start-btn").disabled = live; $("cancel-btn").disabled = !live;
    if (!live) { clearInterval(state.poll); state.poll = null; }
  };
  tick();
  state.poll = setInterval(tick, 1500);
}

function itemCells(it) {
  const p = state.prompts[it.prompt] || {};
  let verdict = "";
  if (it.status === "error") verdict = el("span", { class: "bad" }, it.error || "error");
  else if (it.correct === true) verdict = el("span", { class: "ok" }, "✓ " + (it.answer || ""));
  else if (it.correct === false) verdict = el("span", { class: "bad" }, "✗ " + (it.answer == null ? "no ANSWER line" : it.answer));
  else if (it.verdict) verdict = el("span", { class: it.verdict === "correct" ? "ok" : "bad" }, it.verdict);
  else if (p.category === "proof" || p.category === "visual") verdict = el("span", { class: "muted" }, it.status === "done" ? "to judge" : "");
  return [el("td", {}, it.model), el("td", {}, p.title || it.prompt), el("td", {}, it.status),
          el("td", {}, verdict), el("td", { class: "num" }, fmt(it.ttft, 2, " s")),
          el("td", { class: "num" }, fmt(it.prefill_tps, 0)), el("td", { class: "num" }, fmt(it.decode_tps, 1)),
          el("td", { class: "num" }, it.completion_tokens ?? "—"), el("td", { class: "num" }, fmt(it.seconds, 0, " s"))];
}
const HEAD = ["Model", "Prompt", "Status", "Result", "TTFT", "Prefill tok/s", "Decode tok/s", "Out tok", "Time"];
function headRow() { return el("tr", {}, HEAD.map((h, i) => el("th", { class: i >= 4 ? "num" : "" }, h))); }

function renderProgress(run) {
  const done = run.items.filter(i => !["pending", "running"].includes(i.status)).length;
  const box = clear($("progress"));
  box.className = "";
  box.append(el("p", {}, `Run ${run.id} · ${run.state} · ${done}/${run.items.length} done`,
                Object.entries(run.loads || {}).map(([m, l]) =>
                  el("span", { class: "muted" }, ` · ${m} loaded in ${l.seconds} s${l.error ? " (" + l.error + ")" : ""}`))));
  box.append(el("table", {}, headRow(), run.items.map(it => el("tr", {}, itemCells(it)))));
}

// --------------------------------------------------------------- results --
async function loadRuns() {
  try { state.runs = (await api("/api/runs")).runs; } catch (e) { serverGone(); return; }
  const sel = clear($("run-select"));
  for (const r of state.runs) {
    sel.append(el("option", { value: r.id }, `${r.id} · ${r.state} · ${r.models.join(", ")} · ${r.items} items`));
  }
  if (state.runs.length) showRun(sel.value); else clear($("summary")).append(el("p", { class: "muted" }, "No runs yet."));
}
$("run-select").addEventListener("change", e => showRun(e.target.value));
$("reload-runs").addEventListener("click", loadRuns);

function summarize(run) {
  const by = {};
  for (const it of run.items) {
    const s = by[it.model] ||= { auto: 0, autoOk: 0, judged: 0, judgedOk: 0, ttft: [], pre: [], dec: [], err: 0 };
    if (it.status === "error") s.err++;
    if (it.correct != null) { s.auto++; if (it.correct) s.autoOk++; }
    if (it.verdict) { s.judged++; if (it.verdict === "correct") s.judgedOk++; }
    if (it.category === "speed" || it.category === "math" || it.category === "time") {
      if (it.ttft != null) s.ttft.push(it.ttft);
      if (it.decode_tps != null) s.dec.push(it.decode_tps);
    }
    if (it.category === "speed" && it.prefill_tps != null && (it.prompt_tokens || 0) > 1000) s.pre.push(it.prefill_tps);
  }
  const med = a => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y); return b[Math.floor(b.length / 2)]; };
  return el("table", {}, el("tr", {}, ["Model", "Auto-graded", "Proofs judged correct", "Median TTFT",
                                         "Prefill tok/s (long prompts)", "Median decode tok/s", "Errors"].map((h, i) =>
                                         el("th", { class: i ? "num" : "" }, h))),
    Object.entries(by).map(([m, s]) => el("tr", {}, el("td", {}, m),
      el("td", { class: "num" }, s.auto ? `${s.autoOk}/${s.auto} (${Math.round(100 * s.autoOk / s.auto)}%)` : "—"),
      el("td", { class: "num" }, s.judged ? `${s.judgedOk}/${s.judged}` : "—"),
      el("td", { class: "num" }, fmt(med(s.ttft), 2, " s")), el("td", { class: "num" }, fmt(med(s.pre), 0)),
      el("td", { class: "num" }, fmt(med(s.dec), 1)), el("td", { class: "num" }, s.err))));
}

async function showRun(id) {
  let run;
  try { run = await api("/api/run?id=" + encodeURIComponent(id)); } catch (e) { return; }
  state.current = run;
  clear($("summary")).append(summarize(run),
    el("p", { class: "muted" }, "TTFT and decode are measured by this page's backend from the stream; prefill = prompt tokens ÷ TTFT. Model load time is excluded (each model is loaded before its first prompt)."));
  const box = clear($("items"));
  run.items.forEach((it, idx) => {
    const p = state.prompts[it.prompt] || {};
    const details = el("details", {}, el("summary", {}, "show reply"));
    details.addEventListener("toggle", () => {
      if (!details.open || details.dataset.filled) return;
      details.dataset.filled = "1";
      if (p.notes) details.append(el("p", { class: "muted" }, "Note: " + p.notes));
      if (p.answer && p.answer.length) details.append(el("p", { class: "muted" }, "Expected: " + p.answer.join(" or ")));
      if (it.reasoning_chars) details.append(el("p", { class: "muted" }, `(${it.reasoning_chars} characters of reasoning not shown)`));
      if (p.category === "visual") {
        details.append(it.artifact ? el("iframe", { src: `/artifact?run=${encodeURIComponent(run.id)}&i=${idx}`,
                                                    sandbox: "allow-scripts", style: "width:100%;height:420px;background:#fff;border:0" })
                                   : el("p", { class: "bad" }, "No SVG/HTML found in the reply."));
      }
      details.append(el("pre", { class: "reply" }, it.reply || ""));
      if (p.category === "proof" && it.status === "done") {
        const msg = el("span", { class: "muted" }, it.verdict ? "Your verdict: " + it.verdict : "");
        const set = v => api("/api/verdict", { run: run.id, index: idx, verdict: v })
          .then(() => { msg.textContent = "Your verdict: " + v; it.verdict = v; }).catch(e => msg.textContent = e.message);
        details.append(el("div", { class: "row" }, el("button", { class: "act", onclick: () => set("correct") }, "Proof is correct"),
                          el("button", { class: "act danger", onclick: () => set("flawed") }, "Proof is flawed"), msg));
      }
    });
    box.append(el("table", {}, idx === 0 ? headRow() : null, el("tr", {}, itemCells(it))), details);
  });
}

// ---------------------------------------------------------------- compare --
async function prepareCompare() {
  try { state.runs = (await api("/api/runs")).runs; } catch (e) { serverGone(); return; }
  // newest result per (prompt, model) across runs, judged categories only
  const results = {};
  for (const r of state.runs) {
    let run; try { run = await api("/api/run?id=" + encodeURIComponent(r.id)); } catch (e) { continue; }
    run.items.forEach((it, idx) => {
      const p = state.prompts[it.prompt];
      if (!p || !["proof", "visual"].includes(p.category) || it.status !== "done") return;
      (results[it.prompt] ||= {});
      if (!results[it.prompt][it.model]) results[it.prompt][it.model] = { run: run.id, idx, it };
    });
  }
  state.cmp = results;
  const ps = clear($("cmp-prompt"));
  for (const pid of Object.keys(results)) ps.append(el("option", { value: pid }, state.prompts[pid].title));
  if (!ps.options.length) ps.append(el("option", { value: "" }, "no proof/visual results yet"));
  fillSides();
  renderVotes();
}
function fillSides() {
  const models = Object.keys((state.cmp || {})[$("cmp-prompt").value] || {});
  for (const [sel, i] of [[$("cmp-a"), 0], [$("cmp-b"), 1]]) {
    clear(sel);
    models.forEach(m => sel.append(el("option", { value: m }, m)));
    if (models[i]) sel.value = models[i];
  }
}
$("cmp-prompt").addEventListener("change", fillSides);

$("cmp-show").addEventListener("click", () => {
  const pid = $("cmp-prompt").value, res = (state.cmp || {})[pid] || {};
  let a = $("cmp-a").value, b = $("cmp-b").value;
  if (!res[a] || !res[b] || a === b) { $("cmp-msg").textContent = "Pick two different models."; return; }
  const blind = $("cmp-blind").checked;
  if (blind && Math.random() < 0.5) [a, b] = [b, a];
  const p = state.prompts[pid];
  const side = (label, model) => {
    const r = res[model];
    const body = p.category === "visual"
      ? (r.it.artifact ? el("iframe", { src: `/artifact?run=${encodeURIComponent(r.run)}&i=${r.idx}`, sandbox: "allow-scripts" })
                       : el("p", { class: "bad" }, "No SVG/HTML found in this reply."))
      : el("pre", { class: "reply" }, r.it.reply || "");
    return el("div", { class: "side" }, el("h2", {}, label, " ", el("span", { class: "pill", "data-name": model }, blind ? "hidden" : model)), body);
  };
  clear($("cmp-view")).append(side("A", a), side("B", b));
  $("cmp-vote").style.display = "flex";
  $("cmp-msg").textContent = "";
  $("cmp-vote").dataset.a = a; $("cmp-vote").dataset.b = b; $("cmp-vote").dataset.prompt = pid;
});
document.querySelectorAll("[data-vote]").forEach(btn => btn.addEventListener("click", async () => {
  const d = $("cmp-vote").dataset, res = state.cmp[d.prompt];
  try {
    await api("/api/vote", { prompt: d.prompt, a: d.a, b: d.b, winner: btn.dataset.vote,
                             run_a: res[d.a].run, run_b: res[d.b].run });
    document.querySelectorAll("#cmp-view [data-name]").forEach(n => n.textContent = n.dataset.name);
    $("cmp-msg").textContent = "Saved.";
    renderVotes();
  } catch (e) { $("cmp-msg").textContent = e.message; }
}));

async function renderVotes() {
  let votes;
  try { votes = (await api("/api/votes")).votes; } catch (e) { return; }
  const box = clear($("leaderboard"));
  if (!votes.length) { box.textContent = "No votes yet."; box.className = "muted"; return; }
  box.className = "";
  const tally = {};
  for (const v of votes) {
    for (const m of [v.a, v.b]) tally[m] ||= { w: 0, l: 0, t: 0 };
    if (v.winner === "tie") { tally[v.a].t++; tally[v.b].t++; }
    else { const w = v.winner === "a" ? v.a : v.b, l = v.winner === "a" ? v.b : v.a; tally[w].w++; tally[l].l++; }
  }
  const rows = Object.entries(tally).sort((x, y) => (y[1].w - y[1].l) - (x[1].w - x[1].l));
  box.append(el("table", {}, el("tr", {}, ["Model", "Wins", "Losses", "Ties"].map((h, i) => el("th", { class: i ? "num" : "" }, h))),
    rows.map(([m, t]) => el("tr", {}, el("td", {}, m), el("td", { class: "num" }, t.w), el("td", { class: "num" }, t.l),
                            el("td", { class: "num" }, t.t)))));
}

// ---------------------------------------------------------------- prompts --
function renderPromptList() {
  const box = clear($("prompt-list"));
  for (const p of state.info.prompts) {
    box.append(el("h2", {}, p.title, " ", el("span", { class: "pill" }, CAT_LABEL[p.category] || p.category)),
               el("pre", { class: "reply" }, p.prompt + (p.synthetic_tokens ? `\n\n[+ ~${p.synthetic_tokens} tokens of generated log lines]` : "")),
               p.answer && p.answer.length ? el("p", { class: "muted" }, "Accepted answers: " + p.answer.join(" · ")) : null,
               p.source ? el("p", { class: "muted" }, "Source: " + p.source) : null,
               p.notes ? el("p", { class: "muted" }, "Note: " + p.notes) : null);
  }
}

loadInfo();
