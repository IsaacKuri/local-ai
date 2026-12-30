// Benchmark page. Plain JavaScript, no libraries. Model output is untrusted:
// it is only ever inserted as text (textContent) or shown in sandboxed iframes
// that load /artifact (served with a CSP sandbox by the Python backend).
"use strict";

const state = { info: null, prompts: {}, runs: [], poll: null, cmp: null, rows: [], models: {}, picked: new Set() };
const CAT_LABEL = { math: "Math (auto-graded)", time: "Time & dates (auto-graded)", proof: "Proofs (you judge)",
                    visual: "Visual (A/B by you)", speed: "Speed (timed only)", agent: "Agentic (tools, auto-graded)" };
const DEFAULT_PICK = { math: true, time: true, proof: false, visual: false, speed: true, agent: true };
const SUITES = [{ id: "single", label: "Single" }, { id: "agentic", label: "Agentic" }];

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
function clear(n) { n.replaceChildren(); return n; }
function table(heads, rows, numericFrom = 1) {
  return el("table", {}, el("tr", {}, heads.map((h, i) => el("th", { class: i >= numericFrom ? "num" : "" }, h))),
            rows.map(r => el("tr", {}, r.map((c, i) => el("td", { class: i >= numericFrom ? "num" : "" }, c)))));
}
// every word has to be somewhere in the texts
function matches(query, ...texts) {
  const all = texts.join(" ").toLowerCase();
  return query.toLowerCase().split(/\s+/).every(w => all.includes(w));
}
function groupBy(list, key) {
  const out = new Map();
  for (const x of list) out.set(key(x), [...(out.get(key(x)) || []), x]);
  return out;
}
// what is known about a model id; a profile that was deleted since is only its id
function about(id) { return state.models[id] || { id, name: id, base: id, engine: "", engine_name: "not available now", quantization: "" }; }
// "Muse Glimmer 1.5 30B" and "Muse-Glimmer-1.5-30B" are one model
function family(m) { return m.base.toLowerCase().replace(/[^a-z0-9.]/g, ""); }
function searchText(m) { return [m.id, m.name, m.base, m.engine_name, m.quantization].join(" "); }
function profileName(m) { return m.name.startsWith(m.base + " · ") ? m.name.slice(m.base.length + 3) : m.name; }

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
  if (b.dataset.tab === "board") loadBoard();
  if (b.dataset.tab === "memory") listMemory();
  if (b.dataset.tab === "results") loadRuns();
  if (b.dataset.tab === "energy") loadEnergy();
  if (b.dataset.tab === "compare") prepareCompare();
}));

// ------------------------------------------------------------------- run --
async function loadInfo() {
  let info;
  try { info = await api("/api/info"); } catch (e) { serverGone(); return; }
  state.info = info;
  info.prompts.forEach(p => state.prompts[p.id] = p);
  $("provider").textContent = "Model provider: " + info.provider + (info.models_error ? " — " + info.models_error : "");
  state.models = Object.fromEntries(info.models.map(m => [m.id, m]));
  $("formula").textContent = "Score = " + info.formula + " Models without all results of a suite rank below the complete ones.";
  for (const id of ["board-engine", "models-engine"]) {
    clear($(id)).append(el("option", { value: "" }, "all"),
                        ...[...groupBy(info.models, m => m.engine)].map(([e, ms]) => el("option", { value: e }, ms[0].engine_name)));
  }
  await loadBoard();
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

function shownModels() {
  const scored = new Set(state.rows.map(r => r.model)), engine = $("models-engine").value;
  return state.info.models.filter(m => matches($("models-search").value, searchText(m)) && (!engine || m.engine === engine)
                                       && !($("models-new").checked && scored.has(m.id)));
}
function renderModels() {
  const box = clear($("models")), shown = shownModels(), groups = groupBy(shown, family);
  const count = () => { $("models-count").textContent = state.picked.size ? state.picked.size + " picked" : "none picked"; };
  if (!shown.length) box.append(el("p", { class: "warn" }, state.info.models.length ? "Nothing matches."
    : "No models are ready. Install an engine and download a model in the terminal UI."));
  for (const models of groups.values()) {
    const open = groups.size < 4 || models.some(m => state.picked.has(m.id));
    box.append(el("details", { class: "group", open }, el("summary", {}, el("b", {}, models[0].base), el("span", { class: "muted" }, ` · ${models.length} profile${models.length > 1 ? "s" : ""}`)),
      el("div", { class: "grid" }, models.map(m => el("label", { class: "chk", title: m.id },
        el("input", { type: "checkbox", checked: state.picked.has(m.id),
                      onchange: e => { state.picked[e.target.checked ? "add" : "delete"](m.id); count(); } }),
        el("span", {}, profileName(m), " ", el("span", { class: "muted" }, m.engine_name)))))));
  }
  count();
}
for (const id of ["models-search", "models-engine", "models-new"]) $(id).addEventListener("input", renderModels);
$("models-all").addEventListener("click", () => { shownModels().forEach(m => state.picked.add(m.id)); renderModels(); });
$("models-none").addEventListener("click", () => { state.picked.clear(); renderModels(); });

$("start-btn").addEventListener("click", async () => {
  const models = [...state.picked];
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
    if (!live) { clearInterval(state.poll); state.poll = null; loadBoard(); }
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
  else if (it.quality != null) verdict = el("span", { class: it.quality === 1 ? "ok" : it.quality ? "warn" : "bad" },
    `${it.quality === 1 ? "✓" : "✗"} ${Math.round(it.quality * 100)}% of the goals · ${it.turns} turns`);
  else if (it.verdict) verdict = el("span", { class: it.verdict === "correct" ? "ok" : "bad" }, it.verdict);
  else if (p.category === "proof" || p.category === "visual") verdict = el("span", { class: "muted" }, it.status === "done" ? "to judge" : "");
  return [el("td", {}, about(it.model).name), el("td", {}, p.title || it.prompt), el("td", {}, it.status),
          el("td", {}, verdict), el("td", { class: "num" }, fmt(it.ttft, 2, " s")),
          el("td", { class: "num" }, fmt(it.prefill_tps, 0)), el("td", { class: "num" }, fmt(it.decode_tps, 1)),
          el("td", { class: "num" }, fmt(it.tokens_per_watt, 2)), el("td", { class: "num" }, wh(it.joules)),
          el("td", { class: "num" }, it.completion_tokens ?? "—"), el("td", { class: "num" }, fmt(it.seconds, 0, " s"))];
}
const HEAD = ["Model", "Prompt", "Status", "Result", "TTFT", "Prefill tok/s", "Decode tok/s", "Tok/W", "Energy", "Out tok", "Time"];
function wh(joules) { return joules == null ? "—" : joules < 360000 ? (joules / 3600).toFixed(2) + " Wh" : (joules / 3.6e6).toFixed(3) + " kWh"; }
// watts during a run, with the energy it used
function runPower(run) {
  if ((run.power || []).length < 2) return null;
  return chartCard(powerChart(run.power, `Power during run ${run.id}`, `${wh(run.joules)} in total, with loading · ${run.models.map(m => about(m).name).join(", ").slice(0, 90)}`,
                              run.gpu_scope === "card" ? "Card" : "GPU chip"), "power-" + run.id);
}
function headRow() { return el("tr", {}, HEAD.map((h, i) => el("th", { class: i >= 4 ? "num" : "" }, h))); }

function renderProgress(run) {
  const done = run.items.filter(i => !["pending", "running"].includes(i.status)).length;
  const box = clear($("progress"));
  box.className = "";
  box.append(el("p", {}, `Run ${run.id} · ${run.state} · ${done}/${run.items.length} done`,
                Object.entries(run.loads || {}).map(([m, l]) =>
                  el("span", { class: "muted" }, ` · ${about(m).name} loaded in ${l.seconds} s${l.error ? " (" + l.error + ")" : ""}`))));
  box.append(el("table", {}, headRow(), run.items.map(it => el("tr", {}, itemCells(it)))));
  const power = runPower(run);
  if (power) box.append(power);
}

// ----------------------------------------------------------- leaderboard --
async function loadBoard() {
  try { state.rows = (await api("/api/leaderboard")).rows; } catch (e) { serverGone(); return; }
  renderBoard();
  renderModels();
}
function boardRows() {
  const suite = $("board-suite").value, engine = $("board-engine").value, seen = new Set();
  const complete = s => s && s.done === s.total ? 0 : s ? 1 : 2;
  return state.rows
    .filter(r => matches($("board-search").value, searchText(about(r.model)), r.settings) && (!engine || about(r.model).engine === engine))
    .sort((a, b) => complete(a[suite]) - complete(b[suite]) || (b[suite]?.score ?? 0) - (a[suite]?.score ?? 0))
    .filter(r => { const base = family(about(r.model)); return !$("board-best").checked || !(seen.has(base) || !seen.add(base)); });
}
function scoreCell(s) {
  if (!s) return el("span", { class: "muted" }, "—");
  const partly = s.done < s.total;
  return el("span", { class: partly ? "muted" : "big", title: `${s.results} results` }, s.score.toFixed(1), partly ? ` (${s.done}/${s.total})` : "");
}
function boardTable(rows, ranked) {
  const right = s => s ? Math.round(s.accuracy * 100) + "%" : "—", time = s => fmt(s?.seconds, 0, " s");
  let place = 0;
  return table(["Model", ...SUITES.flatMap(s => [s.label + " score", "Right", "Time"]), "Decode tok/s", "Tok/W", "Prefill tok/s", "First token"], rows.map(r => {
    const m = about(r.model), s = ranked && r[ranked];
    const rank = s && s.done === s.total ? `${++place}. ` : "";
    return [el("div", { title: r.model }, el("b", {}, rank + m.base), el("div", { class: "muted" }, [m.name === m.base ? "" : profileName(m), m.engine_name, r.settings].filter(Boolean).join(" · "))),
            ...SUITES.flatMap(x => [scoreCell(r[x.id]), right(r[x.id]), time(r[x.id])]),
            fmt(r.decode_tps, 1), fmt(r.tokens_per_watt, 2), fmt(r.prefill_tps, 0), fmt(r.ttft, 2, " s")];
  }));
}
function renderBoard() {
  const suite = $("board-suite").value, chosen = SUITES.find(s => s.id === suite), rows = boardRows(), top = rows.slice(0, 15);
  clear($("board")).append(rows.length ? boardTable(rows, suite) : el("p", { class: "muted" }, state.rows.length ? "Nothing matches." : "No results yet: start with the Run tab."));
  const charts = clear($("board-charts")), date = new Date().toISOString().slice(0, 10);
  const bars = top.filter(r => r.single || r.agentic);
  if (bars.length) {
    charts.append(chartCard(barChart(bars.map(r => {
      const m = about(r.model), some = SUITES.filter(s => r[s.id] && r[s.id].done < r[s.id].total).map(s => `${s.id} ${r[s.id].done}/${r[s.id].total}`);
      return { name: m.base, note: [m.name === m.base ? "" : profileName(m), r.settings, ...some].filter(Boolean).join(" · "),
               values: Object.fromEntries(SUITES.map(s => [s.id, r[s.id]?.score])) };
    }), "Benchmark scores", `0 to 100, from accuracy and time · ${date}`, SUITES), "scores-" + date));
  }
  const dots = top.filter(r => r[suite]);
  if (dots.length) {
    charts.append(chartCard(scatterChart(dots.map(r => ({ name: about(r.model).name, x: r[suite].seconds, y: r[suite].accuracy })),
      `${chosen.label}: accuracy and time`, `Top left is best · ${date}`, CHART[suite]), `accuracy-time-${suite}-${date}`));
  }
}
for (const id of ["board-search", "board-engine", "board-suite", "board-best"]) $(id).addEventListener("input", renderBoard);
$("board-csv").addEventListener("click", () => saveCsv("leaderboard-" + new Date().toISOString().slice(0, 10), [
  ["id", "model", "profile", "engine", "quantization", "settings", ...SUITES.flatMap(s => ["score", "accuracy", "seconds", "done", "total"].map(k => `${s.id}_${k}`)),
   "decode_tps", "tokens_per_watt", "prefill_tps", "ttft_s"],
  ...boardRows().map(r => { const m = about(r.model);
    return [r.model, m.base, m.name, m.engine, m.quantization, r.settings, ...SUITES.flatMap(s => ["score", "accuracy", "seconds", "done", "total"].map(k => r[s.id]?.[k])),
            r.decode_tps, r.tokens_per_watt, r.prefill_tps, r.ttft]; })]));

// ---------------------------------------------------------------- memory --
function listMemory() {
  const sel = $("mem-model"), before = sel.value;
  clear(sel);
  for (const models of groupBy(state.info.models.filter(m => matches($("mem-search").value, searchText(m))), family).values())
    sel.append(el("optgroup", { label: models[0].base }, models.map(m => el("option", { value: m.id }, `${m.name} · ${m.engine_name}`))));
  if ([...sel.options].some(o => o.value === before)) sel.value = before;
  showMemory();
}
async function showMemory(context = 0) {
  const m = state.models[$("mem-model").value], view = $("mem-view");
  if (!m) { clear(view).append(el("p", { class: "muted" }, "Nothing matches.")); return; }
  let map;
  try { map = await api(`/api/memory?engine=${encodeURIComponent(m.engine)}&preset=${encodeURIComponent(m.preset_id)}&context=${context}`); }
  catch (e) { clear(view).append(el("p", { class: "bad" }, e.message)); return; }
  if ($("mem-model").value !== m.id) return;                 // another one was picked meanwhile
  const lengths = map.contexts.length ? map.contexts.map(c => c.context) : [map.context];
  clear($("mem-context")).append(...lengths.map(c => el("option", { value: c, selected: c === map.context }, Math.round(c / 1024) + "K")));
  clear(view).append(chartCard(memoryChart(map), `memory-${m.id}-${Math.round(map.context / 1024)}k`), ...map.notes.map(n => el("p", { class: "muted" }, n)));
}
$("mem-search").addEventListener("input", listMemory);
$("mem-model").addEventListener("change", () => showMemory());
$("mem-context").addEventListener("change", e => showMemory(e.target.value));

// --------------------------------------------------------------- results --
async function loadRuns() {
  try { state.runs = (await api("/api/runs")).runs; } catch (e) { serverGone(); return; }
  renderRuns();
  if (state.runs.length) showRun(state.runs[0].id);
}
function renderRuns() {
  const when = r => new Date(r.started * 1000).toLocaleString();
  const rows = state.runs.filter(r => matches($("runs-search").value, r.id, when(r), r.models.map(m => searchText(about(m))).join(" ")));
  clear($("runs")).append(rows.length ? el("table", {}, rows.map(r => el("tr", { class: "pick", "data-run": r.id, onclick: () => showRun(r.id) },
    el("td", {}, when(r)), el("td", {}, r.models.map(m => about(m).name).join(", ")),
    el("td", { class: "muted" }, [r.categories.join(", "), r.settings].filter(Boolean).join(" · ")),
    el("td", { class: "num" }, r.items + " items"), el("td", {}, r.state)))) : el("p", { class: "muted" }, state.runs.length ? "Nothing matches." : "No runs yet."));
}
$("runs-search").addEventListener("input", renderRuns);
$("reload-runs").addEventListener("click", loadRuns);
$("items-search").addEventListener("input", filterItems);
function filterItems() {
  document.querySelectorAll("#items [data-text]").forEach(n => { n.hidden = !matches($("items-search").value, n.dataset.text); });
}

async function showRun(id) {
  let run, rows;
  const query = encodeURIComponent(id);
  try { [run, { rows }] = await Promise.all([api("/api/run?id=" + query), api("/api/leaderboard?run=" + query)]); } catch (e) { return; }
  document.querySelectorAll("#runs tr").forEach(tr => tr.classList.toggle("on", tr.dataset.run === id));
  clear($("summary")).append(boardTable(rows),
    el("p", { class: "muted" }, "Times are measured from the stream; prefill = prompt tokens ÷ time to the first token. Loading the model isn't counted. " +
      "Tok/W = tokens per second ÷ watts of the graphics card and processor while the model wrote. Some drivers report only the GPU chip, not its memory."), runPower(run) || "");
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
      for (const c of it.checks || []) details.append(el("div", { class: c.ok ? "ok" : "bad" }, (c.ok ? "✓ " : "✗ ") + c.goal));
      for (const s of it.log || []) details.append(el("pre", { class: "reply" }, `${s.tool} ${s.arguments}\n→ ${s.answer}`));
      details.append(el("pre", { class: "reply" }, it.reply || ""));
      if (p.category === "proof" && it.status === "done") {
        const msg = el("span", { class: "muted" }, it.verdict ? "Your verdict: " + it.verdict : "");
        const set = v => api("/api/verdict", { run: run.id, index: idx, verdict: v })
          .then(() => { msg.textContent = "Your verdict: " + v; it.verdict = v; }).catch(e => msg.textContent = e.message);
        details.append(el("div", { class: "row" }, el("button", { class: "act", onclick: () => set("correct") }, "Proof is correct"),
                          el("button", { class: "act danger", onclick: () => set("flawed") }, "Proof is flawed"), msg));
      }
    });
    const cells = itemCells(it);
    box.append(el("div", { "data-text": searchText(about(it.model)) + " " + cells.map(c => c.textContent).join(" ") },
                  el("table", {}, headRow(), el("tr", {}, cells)), details));
  });
  filterItems();
}

// ----------------------------------------------------------------- energy --
async function loadEnergy() {
  let rows;
  try { rows = (await api("/api/sessions")).sessions; } catch (e) { serverGone(); return; }
  const box = clear($("energy"));
  if (!rows.length) { box.append(el("p", { class: "muted" }, "No sessions yet. One is saved when a model is unloaded.")); return; }
  const day = s => new Date(s.started * 1000).toISOString().slice(0, 10), sum = (list, key) => list.reduce((n, s) => n + (s[key] || 0), 0);
  const perWatt = list => { const j = sum(list.filter(s => s.tokens), "busy_j"); return j ? sum(list, "tokens") / j : null; };
  const days = [...groupBy(rows, day)].reverse().slice(-60);
  box.append(chartCard(columnChart(days.map(([name, list]) => ({ name: name.slice(5), value: sum(list, "kwh") })), "Energy per day",
                                   `kWh · ${sum(rows, "kwh").toFixed(3)} kWh in ${rows.length} sessions`, "kWh"), "energy-per-day"));
  if (days.length > 1) box.append(chartCard(columnChart(days.map(([name, list]) => ({ name: name.slice(5), value: perWatt(list) || 0 })), "Tokens per watt per day",
                                                        "while the models worked", "tok/W"), "tokens-per-watt-per-day"));
  box.append(el("h2", {}, "By profile"), table(["Profile", "Sessions", "Hours", "kWh", "Tokens", "Tok/W"], [...groupBy(rows, s => s.title)]
    .sort((a, b) => sum(b[1], "kwh") - sum(a[1], "kwh")).map(([title, list]) => [title, list.length, (sum(list, "seconds") / 3600).toFixed(1), sum(list, "kwh").toFixed(4),
                                                                         sum(list, "tokens").toLocaleString(), fmt(perWatt(list), 2)])),
    el("h2", {}, "Sessions"), table(["Started", "Profile", "Hours", "kWh", "Tokens", "Tok/W"], rows.slice(0, 200).map(s => [new Date(s.started * 1000).toLocaleString(),
      s.title + (s.running ? " (running)" : ""), (s.seconds / 3600).toFixed(2), s.kwh.toFixed(4), s.tokens.toLocaleString(), fmt(s.tokens_per_watt, 2)]), 2));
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
    models.forEach(m => sel.append(el("option", { value: m }, about(m).name)));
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
    return el("div", { class: "side" }, el("h2", {}, label, " ", el("span", { class: "pill", "data-name": model }, blind ? "hidden" : about(model).name)), body);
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
    document.querySelectorAll("#cmp-view [data-name]").forEach(n => n.textContent = about(n.dataset.name).name);
    $("cmp-msg").textContent = "Saved.";
    renderVotes();
  } catch (e) { $("cmp-msg").textContent = e.message; }
}));

async function renderVotes() {
  let votes;
  try { votes = (await api("/api/votes")).votes; } catch (e) { return; }
  const box = clear($("votes"));
  if (!votes.length) { box.textContent = "No votes yet."; box.className = "muted"; return; }
  box.className = "";
  const tally = {};
  for (const v of votes) {
    for (const m of [v.a, v.b]) tally[m] ||= { w: 0, l: 0, t: 0 };
    if (v.winner === "tie") { tally[v.a].t++; tally[v.b].t++; }
    else { const w = v.winner === "a" ? v.a : v.b, l = v.winner === "a" ? v.b : v.a; tally[w].w++; tally[l].l++; }
  }
  const rows = Object.entries(tally).sort((x, y) => (y[1].w - y[1].l) - (x[1].w - x[1].l));
  box.append(table(["Model", "Wins", "Losses", "Ties"], rows.map(([m, t]) => [about(m).name, t.w, t.l, t.t])));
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
