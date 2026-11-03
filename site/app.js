import {
  CATEGORIES, DIM, chunkText, cleanReport, makeEmbModel, makeTfidf, meanNormalized, minimalCounterfactual, probaWithout, tokenize,
} from "./engine.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1";
const PDFJS = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/";
const ENCODER = "Xenova/multilingual-e5-base";

const DEFS = {
  C1: ["Infraestructura y vía", "Carril, traviesas, desvíos como elemento físico, taludes, drenaje, catenaria."],
  C2: ["Señalización y protección", "Señales y su visibilidad, enclavamientos, ASFA, ETCS, balizas, detección de trenes."],
  C3: ["Material rodante", "Vehículos: frenos, ruedas, ejes, puertas, registradores; entidades de mantenimiento."],
  C4: ["Formación y competencias", "Formación, reciclaje, habilitaciones, conocimiento de línea, aptitud del personal."],
  C5: ["Procedimientos y normativa", "Reglamentos de circulación, consignas, procedimientos operativos, comunicaciones."],
  C6: ["SGS y organización", "Sistema de gestión de la seguridad, análisis de riesgos, supervisión, coordinación."],
  C7: ["Pasos a nivel y terceros", "Pasos a nivel, intrusos y peatones, vallados, campañas al público."],
};
const nameOf = (c) => DEFS[c][0];
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v !== undefined && v !== null) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d).replace(".", ",");
const pct = (x) => `${Math.round(x * 100)} %`;

const S = { data: {}, cat: 0, sel: null, removed: new Set(), cfMode: false, cur: null };

// ---------- carga ----------
async function bin(url) { return new Float32Array(await (await fetch(url)).arrayBuffer()); }
async function json(url) { return (await fetch(url)).json(); }

async function load() {
  const [results, corpus, examples, vocab, tfidfF, embF, vecs] = await Promise.all([
    json("data/results.json"), json("data/corpus.json"), json("data/examples.json"), json("data/tfidf_vocab.json"),
    bin("data/tfidf.bin"), bin("data/model_emb.bin"), bin("data/corpus_vecs.bin"),
  ]);
  Object.assign(S.data, { results, corpus, examples, tfidf: makeTfidf(vocab, tfidfF), emb: makeEmbModel(embF), vecs });
  S.data.byId = new Map(corpus.map((d, i) => [d.id, { ...d, idx: i }]));
}

// ---------- tooltip ----------
const tip = $("#tooltip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.hidden = false;
  const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
  const y = ev.clientY + 16 + tip.offsetHeight > innerHeight ? ev.clientY - tip.offsetHeight - 10 : ev.clientY + 16;
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
const hideTip = () => { tip.hidden = true; };

// ---------- colores divergentes ----------
function divColor(v, max) {
  const a = Math.min(1, Math.abs(v) / (max || 1));
  const pole = v >= 0 ? "var(--pos)" : "var(--neg)";
  return `color-mix(in oklab, ${pole} ${Math.round(a * 100)}%, var(--mid))`;
}
function hlColor(v, max) {
  const a = Math.min(1, Math.abs(v) / (max || 1));
  const pole = v >= 0 ? "var(--pos)" : "var(--neg)";
  return a < 0.08 ? "transparent" : `color-mix(in srgb, ${pole} ${Math.round(a * 55)}%, transparent)`;
}

// ---------- secciones estáticas ----------
function renderStatic() {
  const R = S.data.results;
  const cmp = Object.fromEntries(R.model_comparison.map((r) => [r.comparacion, r]));
  const kMain = R.kappa.find((k) => k.nivel === "recomendación");
  const tiles = [
    [R.n_reports, "informes de la CIAF", "2006-2026, con sus recomendaciones en ERAIL"],
    ["7", "categorías de recomendación", "un informe puede tener varias"],
    [fmt(cmp.embeddings?.f1_test), "F1 en informes futuros (2016+)", `modelo principal; el de palabras logra ${fmt(cmp.tfidf?.f1_test)}`],
    [fmt(kMain?.kappa), "kappa de las etiquetas", "acuerdo entre la anotación manual y el LLM (169 recomendaciones)"],
  ];
  $("#hero-tiles").replaceChildren(...tiles.map(([n, l, s]) => el("div", { class: "tile" },
    el("div", { class: "num" }, String(n)), el("div", { class: "lbl" }, l), el("div", { class: "sub" }, s))));

  $("#cat-defs").replaceChildren(...CATEGORIES.flatMap((c) => [el("dt", {}, el("b", {}, c), nameOf(c)), el("dd", {}, DEFS[c][1])]));

  const krows = R.kappa.filter((k) => k.nivel === "informe");
  $("#kappa").replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "Nivel"), el("th", { class: "n" }, "n"), el("th", { class: "n" }, "kappa"))),
    el("tbody", {},
      el("tr", {}, el("td", {}, "Recomendación (categoría principal)"), el("td", { class: "n" }, kMain.n), el("td", { class: "n" }, fmt(kMain.kappa))),
      ...krows.map((k) => el("tr", {}, el("td", {}, `Informe · ${k.categoria} ${nameOf(k.categoria)}`), el("td", { class: "n" }, k.n), el("td", { class: "n" }, fmt(k.kappa)))))),
  el("p", { class: "fine" }, "Por encima de 0,8 se considera un acuerdo casi perfecto. La categoría con menos acuerdo es la que también le cuesta más al modelo."));

  const oof = (rows) => rows.find((r) => r.split === "out-of-fold")?.f1_macro;
  const dif = cmp["embeddings - tfidf"] || R.model_comparison.find((r) => /-/.test(r.comparacion) && /emb/.test(r.comparacion) && /tfidf/.test(r.comparacion) && !/enmasc/.test(r.comparacion));
  $("#metrics-table").replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "Modelo"), el("th", { class: "n" }, "F1 validación cruzada"), el("th", { class: "n" }, "F1 test 2016+"), el("th", { class: "n" }, "IC 95 % test"))),
    el("tbody", {},
      el("tr", {}, el("td", {}, "TF-IDF + regresión logística (palabras)"), el("td", { class: "n" }, fmt(oof(R.tfidf_metrics))), el("td", { class: "n" }, fmt(cmp.tfidf.f1_test)), el("td", { class: "n" }, `[${fmt(cmp.tfidf.ic95_inf)}; ${fmt(cmp.tfidf.ic95_sup)}]`)),
      el("tr", {}, el("td", {}, "Embeddings e5 + regresión logística (principal)"), el("td", { class: "n" }, fmt(oof(R.emb_metrics))), el("td", { class: "n" }, fmt(cmp.embeddings.f1_test)), el("td", { class: "n" }, `[${fmt(cmp.embeddings.ic95_inf)}; ${fmt(cmp.embeddings.ic95_sup)}]`)))),
  el("p", { class: "fine" }, dif ? `Diferencia en test: ${fmt(dif.f1_test, 3)} [${fmt(dif.ic95_inf)}; ${fmt(dif.ic95_sup)}], bootstrap pareado de 1.000 réplicas. F1 macro: media del F1 de las 7 categorías.` : "F1 macro: media del F1 de las 7 categorías. Intervalos por bootstrap de 1.000 réplicas."));

  // global
  const gchips = $("#global-chips");
  const drawGlobal = (k) => {
    const c = CATEGORIES[k];
    [...gchips.children].forEach((b, i) => { b.classList.toggle("active", i === k); b.setAttribute("aria-checked", i === k); });
    const tt = R.top_terms.filter((t) => t.categoria === c).slice(0, 12);
    const mx = Math.max(...tt.map((t) => t.coef));
    $("#global-tfidf").replaceChildren(...tt.map((t) => el("div", { class: "rk" },
      el("span", {}, t.termino, t.atajo ? el("span", { class: "tag warn" }, "atajo") : null),
      el("div", { class: "bar", style: `width:${(t.coef / mx) * 100}%` }))));
    const iw = R.ig_top_words.filter((t) => t.categoria === c).slice(0, 12);
    const mi = Math.max(...iw.map((t) => t.ig_total));
    $("#global-ig").replaceChildren(...iw.map((t) => el("div", { class: "rk" },
      el("span", {}, t.palabra, t.atajo ? el("span", { class: "tag warn" }, "atajo") : null),
      el("div", { class: "bar", style: `width:${(t.ig_total / mi) * 100}%` }))));
  };
  gchips.replaceChildren(...CATEGORIES.map((c, k) => el("button", { class: "chip", role: "radio", onclick: () => drawGlobal(k) }, el("b", {}, c), nameOf(c))));
  drawGlobal(5);

  const ev = R.evolution;
  const first = ev[0], last = ev[ev.length - 1];
  const auc = R.emb_auc.find((a) => a.split === "test");
  const weakest = auc ? CATEGORIES.reduce((a, c) => (auc[c] < auc[a] ? c : a)) : "C6";
  const masking = R.masking;
  const findings = [
    `<b>Cambio de etiquetas con el tiempo.</b> C7 pasa del ${pct(first.C7)} de los informes en ${first.periodo} al ${pct(last.C7)} en ${last.periodo}; C6 pasa del ${pct(first.C6)} al ${pct(last.C6)}. El modelo aprende las proporciones del pasado.`,
    `<b>${weakest} es la categoría más débil</b> (AUC ${fmt(auc?.[weakest])} en test). Sus palabras con más peso en el modelo TF-IDF incluyen nombres de accidentes concretos: memoriza en vez de generalizar.`,
    `<b>Atajos.</b> El modelo de palabras se apoya en números, fechas, organismos y lugares. Al enmascararlos el rendimiento casi no cambia (ver repositorio), lo que confirma que eran atajos prescindibles.`,
    `<b>Recomendaciones reiteradas.</b> ${new Set(R.reiterations.filter((r) => /recomendaci/.test(r.tipo)).map((r) => r.occurrence_id)).size} informes reiteran explícitamente recomendaciones anteriores: una posible señal de no implementación.`,
    `<b>Huecos.</b> Hay informes donde el modelo ve con mucha seguridad una categoría que no se recomendó (p. ej. hallazgos de vía sin recomendación de vía). Son candidatos a revisión, no errores demostrados.`,
  ];
  if (!masking) findings.splice(2, 1);
  $("#findings").replaceChildren(...findings.map((h) => el("li", { html: h })));
  document.querySelector('figure img[src$="text_category_evolution.png"] + figcaption').innerHTML =
    `<b>Las categorías cambian con los años.</b> C7 (pasos a nivel) estaba en el ${pct(first.C7)} de los informes de ${first.periodo} y en el ${pct(last.C7)} de ${last.periodo}. Es la causa principal de que el modelo rinda peor en 2016+ que en validación cruzada.`;

  // sanity
  const sv = Object.fromEntries(R.sanity.map((r) => [r.check, r.valor]));
  const tok = R.sanity_tokens;
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const conv = R.convergence;
  const convAt = (m) => mean(conv.filter((r) => r.max_evals === m).map((r) => r.spearman));
  const maxEvals = Math.max(...conv.map((r) => r.max_evals));
  const cards = [
    ["ok", "Fidelidad (borrado)", `${fmt(sv.deletion_auc_top)} vs ${fmt(sv.deletion_auc_random)}`, "Área bajo la curva al quitar fragmentos por importancia frente a al azar (más bajo = la explicación señala lo que importa)."],
    ["ok", "Aleatorizar el transformer", `ρ ${fmt(mean(tok.map((t) => t.rho_random_top1)))} → ${fmt(mean(tok.map((t) => t.rho_random_top12)))}`, "Correlación entre las atribuciones IG originales y las de un modelo con 1 y con 12 capas reinicializadas: caen a cero, así que IG depende de los pesos aprendidos (Adebayo et al., 2018)."],
    ["ok", "Aleatorizar las etiquetas", `ρ ${fmt(sv.labels_random_spearman)}`, `Correlación entre las contribuciones del modelo real y las de uno entrenado con etiquetas barajadas (que solo logra F1 ${fmt(sv.labels_random_f1_oof)}): nula, así que las explicaciones dependen de lo aprendido.`],
    ["ok", "Estabilidad", `ρ ${fmt(sv.stability_spearman_mean)}`, `Correlación media de los rankings de fragmentos entre 5 folds × 3 semillas (mínima ${fmt(sv.stability_spearman_min)}).`],
    ["meh", "IG contra SHAP por palabra", `ρ ${fmt(convAt(500))} → ${fmt(convAt(maxEvals))}`, `Acuerdo moderado entre dos métodos por palabra, con 500 y ${maxEvals.toLocaleString("es")} evaluaciones de SHAP. Las palabras concretas se leen con cautela.`],
  ].filter(Boolean);
  $("#sanity").replaceChildren(...cards.map(([s, t, v, p]) => el("div", { class: "sc" },
    el("div", { class: "st" }, el("span", { class: s, "aria-hidden": "true" }, s === "ok" ? "✓" : "≈"), t),
    el("div", { class: "sv" }, v), el("p", {}, p))));

  // FRA
  const fm = R.fra_metrics.filter((r) => r.modelo === "lightgbm" && r.split === "test");
  if (fm.length) $("#fra-metrics").replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "LightGBM, test 2024-2026"), el("th", { class: "n" }, "variables"), el("th", { class: "n" }, "F1 macro"))),
    el("tbody", {}, ...fm.map((r) => el("tr", {}, el("td", {}, r.variables === "honesto" ? "Honesto (sin fuga)" : "Con fuga"), el("td", { class: "n" }, r.n_features), el("td", { class: "n" }, fmt(r.f1_macro, 3)))))));
  const cons = R.consistency.filter((r) => r.lexico === "manual" && /mismo dominio|familia real|spearman/.test(r.metrica));
  $("#consistency").replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, el("th", {}, "Métrica (léxico manual)"), el("th", { class: "n" }, "valor"), el("th", { class: "n" }, "al azar"))),
    el("tbody", {}, ...cons.map((r) => el("tr", {}, el("td", {}, r.metrica), el("td", { class: "n" }, fmt(r.valor, 1)), el("td", { class: "n" }, fmt(r.control_permutado, 1)))))),
  el("p", { class: "fine" }, "«Al azar» es el mismo cálculo con las asignaciones de dominio permutadas. Las explicaciones de los dos modelos coinciden solo algo más que por azar: cada modelo encuentra su propia evidencia."));
}

// ---------- ejemplos ----------
function renderExamples() {
  const box = $("#example-list");
  const why = (ex) => ex.id === "ES-2566" ? "Angrois · caso de estudio" : "";
  box.replaceChildren(...S.data.examples.map((ex) => {
    const d = S.data.byId.get(ex.id);
    return el("button", { class: "ex", "data-id": ex.id, onclick: () => openExample(ex.id) },
      el("div", { class: "ex-top" }, el("span", {}, ex.id), el("span", {}, d.year)),
      el("div", { class: "ex-title" }, d.title.replace(/\s*\(Spain\)\s*$/, "")),
      el("div", { class: "mini-chips" }, ...d.labels.map((c) => el("span", { class: "mini", title: nameOf(c) }, c)),
        why(ex) ? el("span", { class: "why-tag" }, why(ex)) : null));
  }));
}

function openExample(id) {
  const ex = S.data.examples.find((e) => e.id === id);
  const d = S.data.byId.get(id);
  document.querySelectorAll(".ex").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
  const text = ex.chunks.join(" ");
  const tf = S.data.tfidf.explain(text);
  const drift = Math.max(...tf.proba.map((p, k) => Math.abs(p - ex.proba_tfidf[k])));
  if (drift > 0.01) console.warn(`TF-IDF en el navegador difiere de Python en ${drift.toFixed(3)} (${id})`);
  setCurrent({
    kind: "example", id, title: d.title.replace(/\s*\(Spain\)\s*$/, ""), year: d.year, labels: d.labels, recs: d.recs,
    chunks: ex.chunks, contrib: ex.contrib, probaEmb: ex.proba_emb, tf, ig: ex.ig, docVec: S.data.vecs.subarray(d.idx * DIM, (d.idx + 1) * DIM),
    split: d.split,
  });
}

function setCurrent(cur) {
  S.cur = cur; S.removed = new Set(); S.sel = null; S.cfMode = false; $("#cf-mode").checked = false;
  const p = cur.probaEmb || cur.tf.proba;
  S.cat = p.indexOf(Math.max(...p));
  $("#result").hidden = false;
  $("#r-meta").textContent = cur.kind === "example" ? `${cur.id} · ${cur.year}` : "Tu informe";
  $("#r-title").textContent = cur.title;
  const badges = [];
  if (cur.split === "angrois") badges.push(["Excluido del entrenamiento", "blue"]);
  if (cur.split === "test") badges.push(["Test 2016+: el modelo no lo vio", "blue"]);
  badges.push([`${cur.chunks ? cur.chunks.length : chunkText(cur.text).length} fragmentos`, ""]);
  $("#r-badges").replaceChildren(...badges.map(([t, c]) => el("span", { class: `badge ${c}` }, t)));
  renderAll();
}

// ---------- render del resultado ----------
function renderAll() {
  renderPred(); renderChips(); renderWhy(); renderSimilar(); renderReal();
}

function currentProba() {
  const c = S.cur;
  if (!c.contrib) return null;
  return S.removed.size ? probaWithout(c.contrib, S.data.emb.b, S.removed) : c.probaEmb;
}

function renderPred() {
  const c = S.cur;
  const pe = c.probaEmb, pt = c.tf.proba, pcf = S.removed.size ? currentProba() : null;
  $("#pred-legend").replaceChildren(...[
    pe ? el("span", {}, el("i", { class: "sw-bar" }), "modelo principal") : null,
    el("span", {}, el("i", { class: "sw-dia" }), "modelo de palabras"),
    pcf ? el("span", {}, "▭ sin los fragmentos quitados") : null,
    c.labels ? el("span", {}, "✓ categoría real") : null].filter(Boolean));
  $("#pred").replaceChildren(...CATEGORIES.map((cat, k) => {
    const main = pe ? pe[k] : pt[k];
    const row = el("div", { class: `prow ${k === S.cat ? "sel" : ""}`, onclick: () => { S.cat = k; S.sel = null; renderPred(); renderChips(); renderWhy(); } },
      el("div", { class: "pname" }, el("b", {}, cat), nameOf(cat)),
      el("div", { class: "ptrack" },
        el("div", { class: `pfill ${main < 0.5 ? "off" : ""}`, style: `width:${main * 100}%` }),
        pcf ? el("div", { class: "pfill cf", style: `width:${pcf[k] * 100}%` }) : null,
        el("div", { class: "pthr" }),
        pe ? el("div", { class: "pdia", style: `left:${pt[k] * 100}%` }) : null),
      el("div", { class: "pval" }, fmt(pcf ? pcf[k] : main)),
      el("div", { class: "ptrue", title: c.labels?.includes(cat) ? "categoría real" : "" }, c.labels?.includes(cat) ? "✓" : ""));
    row.addEventListener("mousemove", (ev) => showTip(ev, `<b>${cat}</b> ${nameOf(cat)}<br>principal: <b>${pe ? fmt(pe[k]) : "–"}</b> · palabras: <b>${fmt(pt[k])}</b>${pcf ? `<br>sin los fragmentos quitados: <b>${fmt(pcf[k])}</b>` : ""}${c.labels ? `<br>${c.labels.includes(cat) ? "se recomendó" : "no se recomendó"}` : ""}`));
    row.addEventListener("mouseleave", hideTip);
    return row;
  }));
  $("#emb-cta").hidden = !!pe;
}

function renderChips() {
  $("#why-cat-name").textContent = `${CATEGORIES[S.cat]} ${nameOf(CATEGORIES[S.cat])}`;
  $("#cat-chips").replaceChildren(...CATEGORIES.map((c, k) => el("button", {
    class: `chip ${k === S.cat ? "active" : ""}`, role: "radio", "aria-checked": k === S.cat,
    onclick: () => { S.cat = k; S.sel = null; renderPred(); renderChips(); renderWhy(); },
  }, el("b", {}, c), nameOf(c))));
}

function renderWhy() {
  const c = S.cur, k = S.cat;
  // palabras TF-IDF
  const terms = c.tf.terms[k];
  const isShort = (t) => /\d/.test(t);
  const termEl = (t) => el("span", { class: `term ${isShort(t.term) ? "short" : ""}`, style: `background:${hlColor(t.value, terms[0].value || 1)}`, title: isShort(t.term) ? "contiene números: posible atajo" : "" }, t.term, el("small", {}, (t.value >= 0 ? "+" : "") + fmt(t.value, 3)));
  $("#terms-pos").replaceChildren(...terms.filter((t) => t.value > 0).slice(0, 14).map(termEl));
  const neg = terms.filter((t) => t.value < 0).slice(-14).reverse();
  $("#terms-neg").replaceChildren(...neg.map((t) => el("span", { class: "term", style: `background:${hlColor(t.value, Math.abs(neg[0]?.value || 1))}` }, t.term, el("small", {}, fmt(t.value, 3)))));

  $("#emb-why").hidden = !c.contrib;
  if (!c.contrib) return;
  const col = c.contrib.map((r) => r[k]);
  const max = Math.max(...col.map(Math.abs));
  $("#strip").replaceChildren(...col.map((v, i) => {
    const b = el("button", {
      class: `cell ${S.sel === i ? "sel" : ""} ${S.removed.has(i) ? "removed" : ""}`, style: `background:${divColor(v, max)}`, role: "listitem",
      "aria-label": `Fragmento ${i + 1}, contribución ${fmt(v, 3)}`, onclick: () => clickChunk(i),
    });
    b.addEventListener("mousemove", (ev) => showTip(ev, `Fragmento <b>${i + 1}</b> de ${col.length} · contribución <b>${v >= 0 ? "+" : ""}${fmt(v, 3)}</b><br>${c.chunks[i].slice(0, 160)}…`));
    b.addEventListener("mouseleave", hideTip);
    return b;
  }));
  const order = [...col.keys()].sort((a, b) => col[b] - col[a]);
  const fragEl = (i) => el("div", { class: "frag", style: `--c:${divColor(col[i], max)}`, onclick: () => clickChunk(i, true) },
    el("div", { class: "fmeta" }, el("span", {}, `fragmento ${i + 1}`), el("span", {}, `${col[i] >= 0 ? "+" : ""}${fmt(col[i], 3)}`)),
    el("div", { class: "ftext" }, c.chunks[i]));
  $("#top-pos").replaceChildren(...order.slice(0, 3).filter((i) => col[i] > 0).map(fragEl));
  $("#top-neg").replaceChildren(...order.slice(-2).reverse().filter((i) => col[i] < 0).map(fragEl));
  if (S.sel === null) S.sel = order[0];
  renderChunkDetail();
  renderCf();
}

function clickChunk(i, forceSelect = false) {
  if (S.cfMode && !forceSelect) {
    S.removed.has(i) ? S.removed.delete(i) : S.removed.add(i);
    if (S.removed.size >= S.cur.chunks.length) S.removed.delete(i);
  } else S.sel = i;
  renderPred(); renderWhy();
}

function renderChunkDetail() {
  const c = S.cur, k = S.cat, i = S.sel, cat = CATEGORIES[k];
  const v = c.contrib[i][k];
  const ig = c.ig?.[cat];
  let body, method;
  if (ig && ig.chunk === i) {
    const mx = Math.max(...ig.ig.map(Math.abs));
    body = ig.words.map((w, j) => el("span", { style: `background:${hlColor(ig.ig[j], mx)}`, title: `IG ${fmt(ig.ig[j], 4)}` }, w)).flatMap((s) => [s, " "]);
    method = `Resaltado por Integrated Gradients (por palabra, 50 pasos; error de completitud ${fmt(ig.delta, 3)})`;
  } else {
    const uni = new Map(c.tf.terms[k].filter((t) => !t.term.includes(" ")).map((t) => [t.term, t.value]));
    const mx = Math.max(...[...uni.values()].map(Math.abs));
    body = c.chunks[i].split(/\s+/).map((w) => {
      const t = tokenize(w)[0];
      const val = t ? uni.get(t) : undefined;
      return el("span", { style: val ? `background:${hlColor(val, mx)}` : "" }, w);
    }).flatMap((s) => [s, " "]);
    method = ig ? `Resaltado según el modelo de palabras. IG está precalculado en el fragmento ${ig.chunk + 1}: <a href="#" data-goto="${ig.chunk}">ver</a>` : "Resaltado según el modelo de palabras (IG solo está precalculado para los informes de ejemplo)";
  }
  const box = el("div", { class: "box" },
    el("div", { class: "box-head" }, el("span", {}, `Fragmento ${i + 1} de ${c.chunks.length} · contribución a ${cat}: ${v >= 0 ? "+" : ""}${fmt(v, 3)}`), el("span", { html: method })),
    el("div", { class: "hl" }, ...body));
  box.querySelector("[data-goto]")?.addEventListener("click", (e) => { e.preventDefault(); S.sel = +e.target.dataset.goto; renderWhy(); });
  $("#chunk-detail").replaceChildren(box);
}

function renderCf() {
  const c = S.cur, k = S.cat, cat = CATEGORIES[k];
  $("#cf-reset").hidden = S.removed.size === 0;
  if (!S.removed.size) { $("#cf-result").textContent = ""; return; }
  const p0 = c.probaEmb[k], p1 = currentProba()[k];
  const flipped = (p0 >= 0.5) !== (p1 >= 0.5);
  $("#cf-result").innerHTML = `Sin ${S.removed.size === 1 ? "el fragmento quitado" : `los ${S.removed.size} fragmentos quitados`} (de ${c.chunks.length}), la probabilidad de <b>${cat}</b> pasa de <b>${fmt(p0)}</b> a <b>${fmt(p1)}</b>. ` +
    (flipped ? "<strong>El modelo cambia de decisión.</strong>" : "La decisión no cambia.");
}

function renderSimilar() {
  const c = S.cur;
  $("#similar-card").hidden = !c.docVec;
  if (!c.docVec) return;
  const { corpus, vecs } = S.data;
  const sims = corpus.map((d, i) => {
    if (d.id === c.id || !(d.split === "train" || d.split === "val")) return -2;
    let s = 0; for (let j = 0; j < DIM; j++) s += vecs[i * DIM + j] * c.docVec[j];
    return s;
  });
  const top = [...sims.keys()].sort((a, b) => sims[b] - sims[a]).slice(0, 3);
  const lo = Math.min(...sims.filter((s) => s > -2));
  $("#similar").replaceChildren(...top.map((i) => {
    const d = corpus[i];
    return el("div", { class: "sim" },
      el("div", { class: "sim-top" }, el("span", {}, `${d.id} · ${d.year}`), el("span", {}, `similitud ${fmt(sims[i], 3)}`)),
      el("div", { class: "simbar" }, el("div", { style: `width:${((sims[i] - lo) / (1 - lo)) * 100}%` })),
      el("div", { class: "sim-title" }, d.title.replace(/\s*\(Spain\)\s*$/, "")),
      el("div", { class: "mini-chips" }, ...(d.labels.length ? d.labels.map((x) => el("span", { class: "mini", title: nameOf(x) }, x)) : [el("span", { class: "fine" }, "sin categorías")])),
      el("details", {}, el("summary", {}, `${d.recs.length} ${d.recs.length === 1 ? "recomendación" : "recomendaciones"}`),
        el("ul", {}, ...d.recs.map((r) => el("li", {}, r.cat ? el("b", {}, `${r.cat} `) : null, r.text)))));
  }));
}

function renderReal() {
  const c = S.cur;
  $("#real-card").hidden = !c.recs;
  if (!c.recs) return;
  $("#real-recs").replaceChildren(...c.recs.map((r) => el("div", { class: "rec" },
    el("div", {}, el("div", { class: "rid" }, r.id), r.cat ? el("span", { class: "mini", title: r.cat === "NINGUNA" ? "no es una recomendación" : nameOf(r.cat) }, r.cat) : null),
    el("div", {}, r.text))));
  $("#real-note").textContent = "Texto original de ERAIL (en inglés). Categoría: anotación manual si el informe está en la muestra anotada, LLM en el resto." +
    (c.id === "ES-2566" ? " En Angrois la Comisión Europea pidió una nueva investigación independiente: estas recomendaciones también son discutibles." : "");
}

// ---------- informe propio ----------
async function readPdf(file) {
  if (!window.pdfjsLib) {
    await new Promise((res, rej) => {
      const s = document.createElement("script"); s.src = PDFJS + "pdf.min.js"; s.onload = res; s.onerror = rej; document.head.append(s);
    });
    window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.js";
  }
  const pdf = await window.pdfjsLib.getDocument({ data: await file.arrayBuffer() }).promise;
  let out = "";
  for (let p = 1; p <= pdf.numPages; p++) {
    $("#upload-status").textContent = `Leyendo página ${p} de ${pdf.numPages}…`;
    const content = await (await pdf.getPage(p)).getTextContent();
    out += content.items.map((it) => it.str + (it.hasEOL ? "\n" : " ")).join("") + "\n";
  }
  return out;
}

async function handleFile(file) {
  if (!file) return;
  $("#upload-status").innerHTML = '<span class="spinner"></span>Leyendo…';
  try {
    $("#paste").value = file.name.toLowerCase().endsWith(".txt") ? await file.text() : await readPdf(file);
    $("#upload-status").textContent = `${file.name}: texto extraído. Revísalo si quieres y pulsa «Analizar».`;
  } catch (e) {
    $("#upload-status").textContent = `No se pudo leer el archivo (${e.message}). Prueba a pegar el texto.`;
  }
}

function analyzeUpload() {
  const raw = $("#paste").value;
  if (raw.trim().split(/\s+/).length < 50) { $("#upload-status").textContent = "Hace falta un texto más largo (al menos 50 palabras)."; return; }
  const { text, notes } = cleanReport(raw);
  const words = text.split(/\s+/).length;
  $("#upload-notes").hidden = false;
  $("#upload-notes").replaceChildren(...notes.map((n) => el("p", {}, n)), el("p", {}, `Texto que entra al modelo: ${words.toLocaleString("es")} palabras.`));
  $("#upload-status").textContent = "";
  document.querySelectorAll(".ex").forEach((b) => b.classList.remove("active"));
  setCurrent({ kind: "upload", title: text.split(/\s+/).slice(0, 14).join(" ") + "…", text, tf: S.data.tfidf.explain(text) });
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
}

let extractor = null;
async function runEmbeddings() {
  const c = S.cur;
  const btn = $("#run-emb"), status = $("#emb-status"), bar = $("#emb-progress");
  btn.disabled = true; bar.hidden = false;
  try {
    if (!extractor) {
      status.textContent = "Cargando Transformers.js…";
      const { pipeline, env } = await import(TRANSFORMERS);
      env.allowLocalModels = false;
      const files = {};
      const progress_callback = (p) => {
        if (p.status === "progress" && p.total) {
          files[p.file] = [p.loaded, p.total];
          const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
          bar.firstElementChild.style.width = `${(l / t) * 100}%`;
          status.textContent = `Descargando el modelo: ${(l / 1e6).toFixed(0)} de ${(t / 1e6).toFixed(0)} MB`;
        }
      };
      const tryDevice = async (device) => pipeline("feature-extraction", ENCODER, { dtype: "fp16", device, progress_callback });
      try { extractor = navigator.gpu ? await tryDevice("webgpu") : await tryDevice("wasm"); } catch { extractor = await tryDevice("wasm"); }
    }
    const chunks = chunkText(c.text);
    const embs = [];
    for (let i = 0; i < chunks.length; i += 4) {
      status.textContent = `Codificando fragmentos: ${i} de ${chunks.length}`;
      bar.firstElementChild.style.width = `${(i / chunks.length) * 100}%`;
      const out = await extractor(chunks.slice(i, i + 4).map((t) => "passage: " + t), { pooling: "mean", normalize: true });
      embs.push(...out.tolist());
    }
    const contrib = S.data.emb.contributions(embs);
    c.chunks = chunks; c.contrib = contrib; c.probaEmb = probaWithout(contrib, S.data.emb.b); c.docVec = meanNormalized(embs);
    status.textContent = ""; bar.hidden = true;
    S.cat = c.probaEmb.indexOf(Math.max(...c.probaEmb)); S.sel = null;
    renderAll();
  } catch (e) {
    status.textContent = `Error: ${e.message}. Prueba con otro navegador (Chrome o Edge recientes) o con un texto más corto.`;
  } finally { btn.disabled = false; }
}

// ---------- eventos ----------
function wire() {
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
    $("#tab-ejemplos").hidden = t.dataset.tab !== "ejemplos";
    $("#tab-propio").hidden = t.dataset.tab !== "propio";
  }));
  const drop = $("#drop");
  $("#pdf").addEventListener("change", (e) => handleFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  $("#run-tfidf").addEventListener("click", analyzeUpload);
  $("#run-emb").addEventListener("click", runEmbeddings);
  $("#cf-mode").addEventListener("change", (e) => { S.cfMode = e.target.checked; });
  $("#cf-reset").addEventListener("click", () => { S.removed = new Set(); renderPred(); renderWhy(); });
  $("#cf-auto").addEventListener("click", () => {
    const r = minimalCounterfactual(S.cur.contrib, S.data.emb.b, S.cat);
    S.removed = new Set(r.removed);
    renderPred(); renderWhy();
    if (!r.flipped) $("#cf-result").innerHTML += ` Ni quitando ${r.removed.length} fragmentos cambia: la evidencia está repartida por todo el informe.`;
  });
  $("#theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch { /* sin almacenamiento */ }
  });
  try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch { /* sin almacenamiento */ }
}

wire();
load().then(() => {
  renderStatic(); renderExamples();
  openExample(S.data.examples[0].id);
}).catch((e) => {
  $("#example-list").textContent = `No se pudieron cargar los datos (${e.message}). Si abres el archivo directamente, sirve la carpeta con un servidor local: python -m http.server -d site`;
});
