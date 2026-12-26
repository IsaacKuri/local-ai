// Charts as plain SVG, with every colour and font written into the file: an export looks the same anywhere.
"use strict";

const CHART = { bg: "#1a1f26", fg: "#e6e8eb", muted: "#9aa3ad", grid: "#2a313a", single: "#4fb3ff", agentic: "#e6a23c",
                font: "system-ui, 'Segoe UI', sans-serif" };

function svg(tag, attrs, ...kids) {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  n.append(...kids.flat(Infinity).filter(k => k != null));
  return n;
}
function label(x, y, text, attrs) { return svg("text", { x, y, fill: CHART.fg, "font-size": 12, ...attrs }, String(text)); }
function cut(text, max) { return text.length > max ? text.slice(0, max - 1) + "…" : text; }
function frame(width, height, title, subtitle, ...kids) {
  return svg("svg", { xmlns: "http://www.w3.org/2000/svg", viewBox: `0 0 ${width} ${height}`, width, height, "font-family": CHART.font, role: "img" },
    svg("title", {}, title), svg("rect", { width, height, fill: CHART.bg }),
    label(20, 28, title, { "font-size": 16, "font-weight": 600 }), label(20, 47, subtitle, { fill: CHART.muted }), ...kids);
}
function legend(x, y, entries) {
  return entries.map(([text, color], i) => [svg("rect", { x: x + i * 110, y: y - 10, width: 11, height: 11, fill: color, rx: 2 }),
                                            label(x + 16 + i * 110, y, text)]);
}

// rows: [{ name, note, values: { single, agentic } }]
function barChart(rows, title, subtitle, series) {
  const width = 900, left = 330, bar = 13, step = series.length * (bar + 3) + 16, top = 88, right = 60;
  const height = top + rows.length * step + 34, x = v => left + (width - left - right) * v / 100;
  return frame(width, height, title, subtitle,
    legend(left, 74, series.map(s => [s.label, CHART[s.id]])),
    [0, 25, 50, 75, 100].map(v => [svg("line", { x1: x(v), x2: x(v), y1: top - 4, y2: height - 28, stroke: CHART.grid }),
                                   label(x(v), height - 12, v, { fill: CHART.muted, "text-anchor": "middle" })]),
    rows.map((r, i) => {
      const y = top + i * step;
      return [label(left - 12, y + step / 2 - 9, cut(r.name, 44), { "text-anchor": "end" }),
              label(left - 12, y + step / 2 + 6, cut(r.note, 52), { "text-anchor": "end", "font-size": 10.5, fill: CHART.muted }),
              series.map((s, j) => {
                const v = r.values[s.id], at = y + j * (bar + 3);
                return v == null ? label(left + 5, at + 11, "not tested", { fill: CHART.muted, "font-size": 10.5 })
                  : [svg("rect", { x: left, y: at, width: Math.max(1, x(v) - left), height: bar, fill: CHART[s.id], rx: 2 }),
                     label(x(v) + 6, at + 11, v.toFixed(1), { "font-size": 11 })];
              })];
    }));
}

// points: [{ name, x: seconds, y: accuracy 0..1 }]. Points are numbered: names next to them would overlap.
function scatterChart(points, title, subtitle, color) {
  const width = 900, left = 60, top = 76, plotW = 500, plotH = 340, height = Math.max(top + plotH + 54, top + points.length * 19 + 24);
  const max = Math.max(...points.map(p => p.x)) * 1.1 || 1, low = Math.max(0, Math.floor(Math.min(...points.map(p => p.y)) * 10 - 1) / 10);
  const x = v => left + plotW * v / max, y = v => top + plotH * (1 - (v - low) / (1.03 - low));
  const ticks = [0, 1, 2, 3, 4].map(i => i / 4);
  return frame(width, height, title, subtitle,
    ticks.map(t => { const v = low + (1 - low) * t;
      return [svg("line", { x1: left, x2: left + plotW, y1: y(v), y2: y(v), stroke: CHART.grid }),
              label(left - 8, y(v) + 4, Math.round(v * 100) + "%", { "text-anchor": "end", fill: CHART.muted })]; }),
    ticks.map(t => label(x(max * t), top + plotH + 18, (max * t).toFixed(max < 20 ? 1 : 0), { "text-anchor": "middle", fill: CHART.muted })),
    label(left + plotW / 2, top + plotH + 38, "seconds per prompt (left is faster)", { "text-anchor": "middle", fill: CHART.muted }),
    points.map((p, i) => [svg("circle", { cx: x(p.x), cy: y(p.y), r: 10, fill: color, "fill-opacity": 0.85, stroke: CHART.bg }, svg("title", {}, p.name)),
                          label(x(p.x), y(p.y) + 4, i + 1, { "text-anchor": "middle", fill: "#06121c", "font-size": 11, "font-weight": 600 }),
                          label(left + plotW + 24, top + 8 + i * 19, `${i + 1}  ${cut(p.name, 46)}`, { "font-size": 11.5 })]));
}

// m: a memory map (memmap.py). One bar per place, then the layers, then the context lengths.
function memoryChart(m) {
  const width = 900, left = 20, w = width - 40, out = [];
  const size = { vram: m.card_gib, ram: m.ram_gib };
  let y = 78;
  for (const [place, name] of Object.entries(m.places)) {
    const parts = m.parts.filter(p => p.place === place);
    if (!parts.length) continue;
    const total = m.totals[place], scale = Math.max(size[place] || 0, total);
    const used = place === "vram" && m.vram_gib ? m.vram_gib : total;
    out.push(label(left, y, name, { "font-weight": 600 }),
             label(left + 100, y, size[place] ? `${used.toFixed(1)} of ${size[place].toFixed(0)} GiB` : `${used.toFixed(1)} GiB, not loaded`, { fill: CHART.muted }),
             svg("rect", { x: left, y: y + 9, width: w, height: 30, fill: "#0e1115", stroke: CHART.grid }));
    let x = left;
    for (const p of parts) {
      const px = w * p.gib / scale;
      out.push(svg("rect", { x, y: y + 9, width: Math.max(1, px - 1), height: 30, fill: m.kinds[p.kind].color },
                   svg("title", {}, `${m.kinds[p.kind].label}: ${p.gib.toFixed(2)} GiB`)));
      x += px;
    }
    if (place === "vram" && m.plan_gib) {
      const at = left + w * m.plan_gib / scale;
      out.push(svg("line", { x1: at, x2: at, y1: y + 5, y2: y + 43, stroke: CHART.fg, "stroke-dasharray": "3 3" },
                   svg("title", {}, `Plan at most ${m.plan_gib.toFixed(1)} GiB`)));
    }
    y += 60;
    parts.forEach((p, i) => {
      const cx = left + (i % 4) * (w / 4), cy = y + Math.floor(i / 4) * 19;
      out.push(svg("rect", { x: cx, y: cy - 10, width: 11, height: 11, rx: 2, fill: m.kinds[p.kind].color }),
               label(cx + 16, cy, `${m.kinds[p.kind].label}  ${p.gib.toFixed(2)} GiB`, { "font-size": 11.5 }));
    });
    y += Math.ceil(parts.length / 4) * 19 + 22;
  }
  if (m.layers.length) {
    const most = Math.max(...m.layers.map(l => l.gib)), step = w / m.layers.length;
    out.push(label(left, y, "Layers", { "font-weight": 600 }), label(left + 100, y, "each column is one layer; its height is its size", { fill: CHART.muted }),
             legend(left + 520, y, [["VRAM", m.kinds.layers.color], ["Host RAM", "#d9a441"]]));
    y += 12;
    m.layers.forEach((l, i) => {
      const h = 80 * l.gib / most, inVram = 80 * l.vram_gib / most, x = left + i * step, wide = Math.max(1, step - 2);
      out.push(svg("g", {}, svg("title", {}, `Layer ${l.index}: ${l.gib.toFixed(2)} GiB, ${l.vram_gib.toFixed(2)} in VRAM`),
                   svg("rect", { x, y: y + 80 - h, width: wide, height: h, fill: "#d9a441" }),
                   svg("rect", { x, y: y + 80 - inVram, width: wide, height: inVram, fill: m.kinds.layers.color })));
      if (i % 10 === 0) out.push(label(x, y + 95, l.index, { "font-size": 10.5, fill: CHART.muted }));
    });
    y += 122;
  }
  if (m.contexts.length) {
    out.push(label(left, y, "VRAM by context length", { "font-weight": 600 }));
    y += 12;
    const scale = Math.max(m.card_gib, ...m.contexts.map(c => c.vram_gib)), from = left + 60, room = w - 210;
    for (const c of m.contexts) {
      const rest = Math.max(0, c.vram_gib - c.kv_gib), here = c.context === m.context;
      out.push(label(from - 10, y + 12, c.context >= 2 ** 20 ? c.context / 2 ** 20 + "M" : Math.round(c.context / 1024) + "K",
                     { "text-anchor": "end", "font-weight": here ? 700 : 400 }),
               svg("rect", { x: from, y, width: room * rest / scale, height: 15, fill: "#5b6673" }),
               svg("rect", { x: from + room * rest / scale, y, width: room * c.kv_gib / scale, height: 15, fill: m.kinds.context.color }),
               label(from + room * Math.max(rest + c.kv_gib, c.vram_gib) / scale + 8, y + 12,
                     `${c.vram_gib.toFixed(1)} GiB ${{ yes: "", tight: "· over the plan", no: "· too big" }[c.fits]}`,
                     { "font-size": 11.5, fill: { yes: CHART.fg, tight: "#e6b450", no: "#ef5f5f" }[c.fits] }));
      y += 21;
    }
    const at = from + room * m.card_gib / scale;
    out.push(svg("line", { x1: at, x2: at, y1: y - m.contexts.length * 21 - 3, y2: y, stroke: CHART.fg, "stroke-dasharray": "3 3" }));
    y += 12;
  }
  return frame(width, y + 8, m.title, `Memory map · VRAM ${m.measured ? "measured" : "estimated"} · part sizes ${m.from_files ? "read from the files" : "estimated"}`, ...out);
}

// ---------------------------------------------------------------- export --
function save(name, blob) {
  const a = el("a", { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
function chartSource(node) { return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(node); }
async function savePng(node, name) {
  const img = new Image(), width = +node.getAttribute("width"), height = +node.getAttribute("height");
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(chartSource(node));
  await img.decode();
  const canvas = el("canvas", { width: width * 2, height: height * 2 });      // twice the size: sharp in documents
  canvas.getContext("2d").drawImage(img, 0, 0, width * 2, height * 2);
  canvas.toBlob(b => save(name + ".png", b), "image/png");
}
// A chart with its export buttons.
function chartCard(node, name) {
  return el("div", { class: "chart" }, node, el("div", { class: "row" },
    el("button", { class: "act secondary", onclick: () => savePng(node, name) }, "Save PNG"),
    el("button", { class: "act secondary", onclick: () => save(name + ".svg", new Blob([chartSource(node)], { type: "image/svg+xml" })) }, "Save SVG")));
}
function saveCsv(name, rows) {
  // a cell that starts like a formula would be run by spreadsheet programs
  const cell = v => { const s = v == null ? "" : typeof v === "string" && /^[=+\-@]/.test(v) ? "'" + v : String(v);
                      return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s; };
  save(name + ".csv", new Blob([rows.map(r => r.map(cell).join(",")).join("\n") + "\n"], { type: "text/csv" }));
}
