import {
  CATEGORIES, DIM, chunkText, cleanReport, makeAnonymizer, makeEmbModel, makeTfidf, meanNormalized, minimalCounterfactual, probaWithout, tokenize,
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
  const [results, corpus, examples, vocab, tfidfF, embF, vecs, fra] = await Promise.all([
    json("data/results.json"), json("data/corpus.json"), json("data/examples.json"), json("data/tfidf_vocab.json"),
    bin("data/tfidf.bin"), bin("data/model_emb.bin"), bin("data/corpus_vecs.bin"), json("data/fra_cases.json"),
  ]);
  Object.assign(S.data, { results, corpus, examples, tfidf: makeTfidf(vocab, tfidfF), emb: makeEmbModel(embF), vecs, fra });
  S.data.byId = new Map(corpus.map((d, i) => [d.id, { ...d, idx: i }]));
}

// Modelos entrenados con todos los informes (2006-2026): solo para textos subidos. Los ejemplos usan el modelo
// de la evaluación honesta (entrenado con 2006-2015), para que «no lo vio» sea verdad.
async function loadFull() {
  if (S.data.tfidfFull) return;
  const [vocab, tf, emb, lexicon] = await Promise.all([json("data/tfidf_full_vocab.json"), bin("data/tfidf_full.bin"),
    bin("data/model_emb_full.bin"), json("data/lexicon.json")]);
  S.data.anonymize = makeAnonymizer(lexicon);
  S.data.tfidfFull = makeTfidf(vocab, tf);
  S.data.embFull = makeEmbModel(emb);
}
const embFor = (c) => (c.kind === "upload" ? S.data.embFull : S.data.emb);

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
  const deploy = R.emb_metrics.find((r) => /despliegue/.test(r.evaluacion));
  const tiles = [
    [R.n_reports, "informes de la CIAF", "2006-2026, con sus recomendaciones en ERAIL"],
    ["7", "categorías de recomendación", "un informe puede tener varias"],
    [fmt(R.principal?.f1_test ?? deploy?.f1_macro), "F1 en informes futuros (2016+)", `modelo principal, entrenado con 2006-2015; el de palabras logra ${fmt(cmp.tfidf?.f1_test)}`],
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
      el("tr", {}, el("td", {}, "TF-IDF + regresión logística (palabras, entrenado con 2006-2012)"), el("td", { class: "n" }, fmt(oof(R.tfidf_metrics))), el("td", { class: "n" }, fmt(cmp.tfidf.f1_test)), el("td", { class: "n" }, `[${fmt(cmp.tfidf.ic95_inf)}; ${fmt(cmp.tfidf.ic95_sup)}]`)),
      el("tr", {}, el("td", {}, "Embeddings e5 + regresión logística (entrenado con 2006-2012)"), el("td", { class: "n" }, fmt(oof(R.emb_metrics))), el("td", { class: "n" }, fmt(cmp.embeddings.f1_test)), el("td", { class: "n" }, `[${fmt(cmp.embeddings.ic95_inf)}; ${fmt(cmp.embeddings.ic95_sup)}]`)))),
  ...(R.llm_comparison?.length ? [
    el("p", {}, "Modelo de uso real: se reentrena con 2006-2015, da más peso a los informes recientes (un informe de hace 2 años pesa 1/e), porque las categorías cambian mucho con los años, y lee el texto con los nombres propios anonimizados (estaciones, trenes y empresas pasan a NOMBRE), para que no memorice casos concretos. El peso y la regularización se eligieron prediciendo 2011-2012 y 2013-2015 con los años anteriores, sin mirar 2016+. Comparación con el mismo modelo sin anonimizar, con un fine-tuning de BETO y con un LLM que lee el informe:"),
    el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Modelo"), el("th", { class: "n" }, "F1 test 2016+"), el("th", { class: "n" }, "AUC test"), el("th", { class: "n" }, "Diferencia con el principal (IC 95 %)"))),
      el("tbody", {}, ...R.llm_comparison.map((r) => el("tr", {}, el("td", {}, r.modelo), el("td", { class: "n" }, fmt(r.f1_macro)), el("td", { class: "n" }, fmt(r.roc_auc_macro)),
        el("td", { class: "n" }, /principal/.test(r.modelo) ? "–" : `${fmt(r.dif_vs_e5)} [${fmt(r.ic95_inf)}; ${fmt(r.ic95_sup)}]`)))))] : []),
  el("p", { class: "fine" }, dif ? `Diferencia en test entre los dos modelos entrenados con 2006-2012: ${fmt(dif.f1_test, 3)} [${fmt(dif.ic95_inf)}; ${fmt(dif.ic95_sup)}], bootstrap pareado de 1.000 réplicas. F1 macro: media del F1 de las 7 categorías.` : "F1 macro: media del F1 de las 7 categorías. Intervalos por bootstrap de 1.000 réplicas."));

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
    const before = (R.ig_top_words_before || []).filter((t) => t.categoria === c).slice(0, 10).map((t) => t.palabra);
    const mem = Object.fromEntries((R.memorization || []).filter((m) => m.categoria === c).map((m) => [m.modelo, m]));
    $("#global-ig").replaceChildren(...iw.map((t) => el("div", { class: "rk" },
      el("span", {}, t.palabra, /^(nombre|num)$/.test(t.palabra) ? el("span", { class: "tag" }, "marcador") : null),
      el("div", { class: "bar", style: `width:${(t.ig_total / mi) * 100}%` }))),
      ...(before.length ? [el("p", { class: "fine" }, el("b", {}, "Antes de anonimizar: "), before.join(", "),
        mem.principal ? ` (${mem.principal.palabras_de_caso_top10} palabras de caso en el top-10; después, ${mem.anonimizado?.palabras_de_caso_top10 ?? "–"})` : "")] : []));
  };
  gchips.replaceChildren(...CATEGORIES.map((c, k) => el("button", { class: "chip", role: "radio", onclick: () => drawGlobal(k) }, el("b", {}, c), nameOf(c))));
  drawGlobal(5);

  const ev = R.evolution;
  const first = ev[0], last = ev[ev.length - 1];
  const auc = R.principal?.auc || R.emb_auc.find((a) => /despliegue/.test(a.evaluacion)) || R.emb_auc.find((a) => a.split === "test");
  const weakest = auc ? CATEGORIES.reduce((a, c) => (auc[c] < auc[a] ? c : a)) : "C6";
  const masking = R.masking;
  const caseWords = (M) => (R.memorization || []).filter((m) => m.modelo === M).reduce((a, m) => a + m.palabras_de_caso_top10, 0);
  const findings = [
    `<b>Cambio de etiquetas con el tiempo.</b> C7 pasa del ${pct(first.C7)} de los informes en ${first.periodo} al ${pct(last.C7)} en ${last.periodo}; C6 pasa del ${pct(first.C6)} al ${pct(last.C6)}. El modelo aprende las proporciones del pasado.`,
    `<b>${weakest} es la categoría más débil</b> (AUC ${fmt(auc?.[weakest])} en test). Casi no hay informes de ${weakest} antes de 2013: el modelo tiene muy pocos ejemplos de los que aprender.`,
    `<b>El modelo memorizaba casos concretos, y se corrigió.</b> Integrated Gradients mostró que, para C2, C4, C5 y C6, las palabras que más pesaban eran nombres de estaciones, trenes y empresas (Toro, Tardienta, el tren 25538…): aprendía qué accidentes tuvieron cada categoría, no qué hallazgos llevan a ella. Al anonimizar los nombres propios, las palabras de caso en el top-10 bajan de ${caseWords("principal")} a ${caseWords("anonimizado")} de 70 y el F1 en 2016+ no empeora (${fmt(R.anon_comparison?.[0]?.f1_test)} → ${fmt(R.principal?.f1_test)}).`,
    `<b>Atajos.</b> El modelo de palabras se apoya en números, fechas, organismos y lugares. Al enmascararlos el rendimiento casi no cambia (ver repositorio): eran atajos prescindibles.`,
    `<b>Recomendaciones reiteradas.</b> ${new Set(R.reiterations.filter((r) => /recomendaci/.test(r.tipo)).map((r) => r.occurrence_id)).size} informes reiteran explícitamente recomendaciones anteriores: una posible señal de no implementación.`,
    `<b>Huecos.</b> Hay informes donde el modelo ve con mucha seguridad una categoría que no se recomendó (p. ej. hallazgos de vía sin recomendación de vía). Son candidatos a revisión, no errores demostrados.`,
  ];
  if (!masking) findings.splice(3, 1);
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

// ---------- FRA: waterfall de SHAP ----------
const FRA_NAMES = { T: "Vía", H: "Factor humano", S: "Señalización", E: "Material rodante", M: "Otros / externos" };
function renderFra() {
  const { cases } = S.data.fra;
  const pick = $("#fra-pick");
  const draw = (j) => {
    [...pick.children].forEach((b, i) => b.classList.toggle("active", i === j));
    const c = cases[j];
    const steps = [{ label: "Valor base (media del modelo)", start: 0, end: c.base, base: true }];
    let acc = c.base;
    for (const f of c.features) { steps.push({ label: f.name, value: f.value, start: acc, end: acc + f.shap, d: f.shap }); acc += f.shap; }
    steps.push({ label: "Resto de variables", start: acc, end: acc + c.rest, d: c.rest }); acc += c.rest;
    steps.push({ label: `Puntuación final para «${FRA_NAMES[c.pred]}»`, start: 0, end: acc, base: true });
    const lo = Math.min(0, ...steps.flatMap((s) => [s.start, s.end])), hi = Math.max(0, ...steps.flatMap((s) => [s.start, s.end]));
    const x = (v) => ((v - lo) / (hi - lo)) * 100;
    $("#fra-wf").replaceChildren(
      el("div", { class: "wf-head" },
        el("div", {}, el("b", {}, `Accidente del ${c.date}`), ` · causa real: ${FRA_NAMES[c.true]} · predicha: ${FRA_NAMES[c.pred]} `,
          el("span", { class: `match ${c.true === c.pred ? "yes" : "no"}` }, c.true === c.pred ? "✓ acierto" : "✗ error")),
        el("div", { class: "fine" }, Object.entries(c.proba).map(([k, v]) => `${FRA_NAMES[k]} ${fmt(v)}`).join(" · "))),
      el("div", { class: "wf" }, ...steps.map((s) => {
        const a = Math.min(x(s.start), x(s.end)), w = Math.max(Math.abs(x(s.end) - x(s.start)), 0.6);
        const row = el("div", { class: "wf-row" },
          el("div", { class: "wf-label" }, s.label, s.value !== undefined && s.value !== null ? el("span", { class: "fine" }, ` = ${typeof s.value === "number" ? s.value.toLocaleString("es") : s.value}`) : null),
          el("div", { class: "wf-track" }, el("div", { class: "wf-zero", style: `left:${x(0)}%` }),
            el("div", { class: `wf-bar ${s.base ? "base" : s.d >= 0 ? "pos" : "neg"}`, style: `left:${a}%;width:${w}%` })),
          el("div", { class: "wf-val" }, s.base ? fmt(s.end) : `${s.d >= 0 ? "+" : ""}${fmt(s.d)}`));
        return row;
      })),
      el("details", { class: "how" }, el("summary", {}, "Narrativa del parte y causa codificada"),
        el("p", {}, el("b", {}, "Causa (FRA): "), c.cause), el("p", { class: "narr" }, c.narrative)));
  };
  pick.replaceChildren(...cases.map((c, j) => el("button", { class: "chip", onclick: () => draw(j) },
    `${c.date} · ${FRA_NAMES[c.true]}${c.true === c.pred ? "" : ` → ${FRA_NAMES[c.pred]}`}`)));
  draw(0);
}

// ---------- patrones de las investigaciones ----------
function renderPatterns() {
  const R = S.data.results;
  $("#gaps").replaceChildren(...R.gaps_top.map((g) => el("div", { class: "pat" },
    el("div", { class: "pat-top" }, el("span", { class: "mini" }, g.categoria), ` ${nameOf(g.categoria)} · `, el("b", {}, `${g.occurrence_id} (${g.year})`)),
    el("p", { class: "fine" }, `El modelo da ${fmt(g.p_oof)} a ${g.categoria} sin haberlo visto (validación cruzada), pero el informe solo recomendó: ${g.categorias_emitidas || "nada"}.`),
    el("blockquote", {}, `«${String(g.fragmento_evidencia).slice(0, 320)}…»`))));
  const reit = R.reiterations.filter((r) => /reitera recomendaci/.test(r.tipo));
  $("#reit-count").textContent = `${new Set(reit.map((r) => r.occurrence_id)).size} informes (${reit.length} menciones)`;
  $("#reiterations").replaceChildren(...reit.map((r) => el("div", { class: "rec" },
    el("div", {}, el("div", { class: "rid" }, r.occurrence_id), el("div", { class: "rid" }, r.year)),
    el("div", {}, String(r.texto).slice(0, 260) + (String(r.texto).length > 260 ? "…" : ""), r.referencias_citadas ? el("span", { class: "fine" }, ` (cita: ${r.referencias_citadas})`) : null))));
  $("#families").replaceChildren(...R.recurrent_families.map((f) => el("div", { class: "pat" },
    el("div", { class: "pat-top" }, el("span", { class: "mini" }, f.categoria_dominante), ` ${f.n_investigaciones} investigaciones · ${f.n_recomendaciones} recomendaciones · ${f["años"]}`),
    el("p", { class: "fine" }, f.investigaciones),
    el("blockquote", {}, el("b", {}, `${f["año_min"]}: `), `«${String(f.ejemplo_antiguo).slice(0, 220)}…»`),
    el("blockquote", {}, el("b", {}, `${f["año_max"]}: `), `«${String(f.ejemplo_reciente).slice(0, 220)}…»`))));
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
  if (cur.kind === "upload") badges.push(["Modelo entrenado con todos los informes (2006-2026)", "blue"]);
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
  return S.removed.size ? probaWithout(c.contrib, embFor(c).b, S.removed) : c.probaEmb;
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

const METHODS = {
  ig: ["Integrated Gradients", "gradientes integrados desde un texto vacío (Captum, 50 pasos)"],
  shap: ["SHAP", "valores de Shapley aproximados quitando palabras (500 evaluaciones)"],
  lime: ["LIME", "modelo lineal local ajustado sobre 500 versiones del fragmento con palabras quitadas"],
  tfidf: ["Modelo de palabras", "coeficientes TF-IDF del modelo de base (no explica al modelo principal)"],
};
S.method = "ig";

function renderChunkDetail() {
  const c = S.cur, k = S.cat, i = S.sel, cat = CATEGORIES[k];
  const v = c.contrib[i][k];
  const att = c.ig?.[cat];
  const here = att && att.chunk === i;
  const words = c.chunks[i].split(/\s+/);
  const available = ["tfidf", ...(here ? ["ig", ...(att.shap ? ["shap", "lime"] : [])] : [])];
  const method = available.includes(S.method) ? S.method : (here ? "ig" : "tfidf");
  let values;
  if (method === "tfidf") {
    const uni = new Map(c.tf.terms[k].filter((t) => !t.term.includes(" ")).map((t) => [t.term, t.value]));
    values = words.map((w) => { const t = tokenize(w)[0]; return (t && uni.get(t)) || 0; });
  } else values = att[method];
  const mx = Math.max(...values.map(Math.abs)) || 1;
  const body = words.map((w, j) => el("span", { style: values[j] ? `background:${hlColor(values[j], mx)}` : "", title: values[j] ? `${METHODS[method][0]}: ${fmt(values[j], 4)}` : "" }, w)).flatMap((x) => [x, " "]);

  const seg = el("div", { class: "seg", role: "radiogroup", "aria-label": "Método de atribución" },
    ...["ig", "shap", "lime", "tfidf"].map((m) => el("button", {
      class: `seg-btn ${m === method ? "active" : ""}`, role: "radio", "aria-checked": m === method,
      disabled: available.includes(m) ? null : "", title: available.includes(m) ? METHODS[m][1] : "no precalculado para este fragmento",
      onclick: () => { S.method = m; renderChunkDetail(); },
    }, METHODS[m][0])));
  let note;
  if (!here) {
    note = att ? el("p", { class: "fine", html: `IG, SHAP y LIME están precalculados en el fragmento que más empuja ${cat} (el ${att.chunk + 1}): <a href="#" data-goto="${att.chunk}">ir a él</a>.` })
      : el("p", { class: "fine" }, c.kind === "upload" ? "IG, SHAP y LIME necesitan el transformer con gradientes o miles de evaluaciones: solo están precalculados para los informes de ejemplo." : "");
  } else if (att.agree) {
    const a = att.agree;
    note = el("p", { class: "fine agree" }, `Acuerdo entre métodos en este fragmento (correlación de Spearman entre las ${words.length} palabras · palabras en común en el top 10): `,
      el("b", {}, `IG-SHAP ${fmt(a.ig_shap.spearman)} · ${a.ig_shap.top10}`), " | ", el("b", {}, `IG-LIME ${fmt(a.ig_lime.spearman)} · ${a.ig_lime.top10}`), " | ",
      el("b", {}, `SHAP-LIME ${fmt(a.shap_lime.spearman)} · ${a.shap_lime.top10}`),
      ". Si los métodos discrepan, ninguna palabra concreta es «la» explicación: fíate más de los fragmentos que de las palabras.");
  } else note = el("p", { class: "fine" }, `SHAP y LIME solo se precalcularon para las categorías predichas o reales del informe.`);
  const box = el("div", { class: "box" },
    el("div", { class: "box-head" }, el("span", {}, `Fragmento ${i + 1} de ${c.chunks.length} · contribución a ${cat}: ${v >= 0 ? "+" : ""}${fmt(v, 3)}`), seg),
    el("p", { class: "fine method-desc" }, `${METHODS[method][0]}: ${METHODS[method][1]}.${method === "ig" ? ` Error de completitud ${fmt(att.delta, 3)}.` : ""}`),
    el("div", { class: "hl" }, ...body), note);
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

function rankSimilar(c) {
  const { corpus, vecs } = S.data;
  // ejemplos: solo informes de entrenamiento (lo que el modelo conocía); informe subido: todo el corpus
  const allowed = (d) => d.id !== c.id && d.split !== "angrois" && (c.kind === "upload" || d.split === "train" || d.split === "val");
  const sims = corpus.map((d, i) => {
    if (!allowed(d)) return -2;
    let s = 0; for (let j = 0; j < DIM; j++) s += vecs[i * DIM + j] * c.docVec[j];
    return s;
  });
  return { sims, order: [...sims.keys()].filter((i) => sims[i] > -2).sort((a, b) => sims[b] - sims[a]) };
}

function renderSimilar() {
  const c = S.cur;
  $("#similar-card").hidden = !c.docVec;
  if (!c.docVec) return;
  const { corpus } = S.data;
  const { sims, order } = rankSimilar(c);
  const top = order.slice(0, 3);
  const lo = sims[order[order.length - 1]];
  $("#similar-note").textContent = c.kind === "upload"
    ? "Los informes del corpus (2006-2026) más parecidos según el modelo, y lo que se recomendó en ellos. Es una explicación por ejemplos: «el modelo te ve como a estos»."
    : "Los informes del entrenamiento (2006-2015) más parecidos según el modelo, y lo que se recomendó en ellos. Es una explicación por ejemplos: «el modelo te ve como a estos».";
  $("#similar").replaceChildren(...top.map((i) => {
    const d = corpus[i];
    return el("div", { class: "sim" },
      el("div", { class: "sim-top" }, el("span", {}, `${d.id} · ${d.year}`), el("span", {}, `similitud ${fmt(sims[i], 3)}`)),
      el("div", { class: "simbar" }, el("div", { style: `width:${((sims[i] - lo) / (sims[top[0]] - lo || 1)) * 100}%` })),
      el("div", { class: "sim-title" }, d.title.replace(/\s*\(Spain\)\s*$/, "")),
      el("div", { class: "mini-chips" }, ...(d.labels.length ? d.labels.map((x) => el("span", { class: "mini", title: nameOf(x) }, x)) : [el("span", { class: "fine" }, "sin categorías")])),
      el("details", {}, el("summary", {}, `${d.recs.length} ${d.recs.length === 1 ? "recomendación" : "recomendaciones"}`),
        el("ul", {}, ...d.recs.map((r) => el("li", {}, r.cat ? el("b", {}, `${r.cat} `) : null, r.text)))));
  }));
}

// Recomendaciones sugeridas: para cada categoría que predice el modelo, las recomendaciones de esa categoría
// emitidas en los informes pasados más parecidos. Se comparan con las reales del informe.
function suggestions(c, perCat = 2, pool = 15) {
  if (!c.docVec) return null;
  const { corpus } = S.data;
  const { sims, order } = rankSimilar(c);
  const p = c.probaEmb || c.tf.proba;
  const out = [];
  CATEGORIES.forEach((cat, k) => {
    if (p[k] < 0.5) return;
    const recs = [];
    for (const i of order.slice(0, pool)) {
      for (const r of corpus[i].recs) if (r.cat === cat && recs.length < perCat && !recs.some((x) => x.text === r.text)) recs.push({ ...r, from: corpus[i].id, year: corpus[i].year, sim: sims[i] });
      if (recs.length >= perCat) break;
    }
    out.push({ cat, p: p[k], recs });
  });
  return out;
}

function renderReal() {
  const c = S.cur;
  const sug = suggestions(c);
  const realCats = new Set((c.recs || []).map((r) => r.cat));
  $("#real-card").hidden = !c.recs && !sug;
  $("#real-h").textContent = c.recs ? "4 · Sugeridas por el modelo frente a lo que se recomendó" : "4 · Recomendaciones sugeridas";
  const sugCol = el("div", {}, el("h5", {}, "Sugeridas (a partir de casos parecidos)"),
    ...(sug ? (sug.length ? sug.map((g) => el("div", { class: "sug" },
      el("div", { class: "sug-head" }, el("span", { class: "mini" }, g.cat), ` ${nameOf(g.cat)} · p = ${fmt(g.p)}`,
        c.recs ? el("span", { class: `match ${realCats.has(g.cat) ? "yes" : "no"}` }, realCats.has(g.cat) ? "✓ se recomendó" : "✗ no se recomendó") : null),
      ...(g.recs.length ? g.recs.map((r) => el("div", { class: "rec" }, el("div", { class: "rid" }, `${r.from}`, el("br"), r.year), el("div", {}, r.text)))
        : [el("p", { class: "fine" }, "Ningún informe parecido tiene recomendaciones de esta categoría.")])))
      : [el("p", { class: "fine" }, "El modelo no predice ninguna categoría por encima de 0,5.")])
      : [el("p", { class: "fine" }, "Necesita el análisis completo (modelo principal) para buscar casos parecidos.")]));
  const predCats = new Set(sug ? sug.map((g) => g.cat) : []);
  const realCol = c.recs ? el("div", {}, el("h5", {}, "Lo que de verdad se recomendó"),
    ...c.recs.map((r) => el("div", { class: "rec" },
      el("div", {}, el("div", { class: "rid" }, r.id), r.cat ? el("span", { class: "mini", title: r.cat === "NINGUNA" ? "no es una recomendación" : nameOf(r.cat) }, r.cat) : null,
        r.cat && r.cat !== "NINGUNA" && sug ? el("div", { class: `match ${predCats.has(r.cat) ? "yes" : "no"}` }, predCats.has(r.cat) ? "✓ predicha" : "✗ no predicha") : null),
      el("div", {}, r.text)))) : null;
  $("#real-recs").replaceChildren(el("div", { class: c.recs ? "two" : "" }, sugCol, realCol));
  $("#real-note").textContent = "Las sugeridas no las redacta el modelo: son recomendaciones reales de informes anteriores parecidos, en las categorías que predice. Texto original de ERAIL (en inglés)." +
    (c.recs ? " Categoría de las reales: anotación manual si el informe está en la muestra anotada, LLM en el resto." : "") +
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

async function analyzeUpload() {
  const raw = $("#paste").value;
  if (raw.trim().split(/\s+/).length < 50) { $("#upload-status").textContent = "Hace falta un texto más largo (al menos 50 palabras)."; return; }
  const { text, notes } = cleanReport(raw);
  const words = text.split(/\s+/).length;
  $("#upload-notes").hidden = false;
  $("#upload-notes").replaceChildren(...notes.map((n) => el("p", {}, n)), el("p", {}, `Texto que entra al modelo: ${words.toLocaleString("es")} palabras.`));
  $("#upload-status").textContent = "";
  document.querySelectorAll(".ex").forEach((b) => b.classList.remove("active"));
  $("#upload-status").innerHTML = '<span class="spinner"></span>Cargando los modelos…';
  await loadFull();
  $("#upload-status").textContent = "";
  setCurrent({ kind: "upload", title: text.split(/\s+/).slice(0, 14).join(" ") + "…", text, tf: S.data.tfidfFull.explain(text) });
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
    // el modelo principal se entrenó con los nombres propios anonimizados: el texto subido se anonimiza igual
    const chunks = chunkText(c.kind === "upload" ? S.data.anonymize(c.text) : c.text);
    const embs = [];
    for (let i = 0; i < chunks.length; i += 4) {
      status.textContent = `Codificando fragmentos: ${i} de ${chunks.length}`;
      bar.firstElementChild.style.width = `${(i / chunks.length) * 100}%`;
      const out = await extractor(chunks.slice(i, i + 4).map((t) => "passage: " + t), { pooling: "mean", normalize: true });
      embs.push(...out.tolist());
    }
    const model = embFor(c);
    const contrib = model.contributions(embs);
    c.chunks = chunks; c.contrib = contrib; c.probaEmb = probaWithout(contrib, model.b); c.docVec = meanNormalized(embs);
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
    const r = minimalCounterfactual(S.cur.contrib, embFor(S.cur).b, S.cat);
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
  renderStatic(); renderExamples(); renderFra(); renderPatterns();
  openExample(S.data.examples[0].id);
}).catch((e) => {
  $("#example-list").textContent = `No se pudieron cargar los datos (${e.message}). Si abres el archivo directamente, sirve la carpeta con un servidor local: python -m http.server -d site`;
});
