// RAIL-X · auditoría de informes de investigación ferroviaria.
// Cada informe del corpus trae su análisis precalculado (site/data/informes/<id>.json, src/web/export_reports.py)
// hecho por un modelo que no lo vio al entrenar. Los informes propios se analizan en el navegador.
import { CATEGORIES, chunkText, cleanReport, makeAnonymizer, makeEmbModel, minimalCounterfactual, probaWithout } from "./engine.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1";
const PDFJS = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/";
const ENCODER = "Xenova/multilingual-e5-base";
const DIM = 768;

const CAT = {
  C1: ["Infraestructura y vía", "Carril, traviesas, desvíos, taludes, drenaje, catenaria."],
  C2: ["Señalización y protección", "Señales y su visibilidad, enclavamientos, ASFA, ETCS, balizas."],
  C3: ["Material rodante", "Frenos, ruedas, ejes, puertas, registradores; mantenimiento de vehículos."],
  C4: ["Formación y competencias", "Formación, reciclaje, habilitaciones, conocimiento de línea."],
  C5: ["Procedimientos y normativa", "Reglamentos, consignas, procedimientos operativos, comunicaciones."],
  C6: ["Gestión de la seguridad", "Sistema de gestión de la seguridad, riesgos, supervisión, coordinación."],
  C7: ["Pasos a nivel y terceros", "Pasos a nivel, intrusos y peatones, vallados, campañas al público."],
};
const nameOf = (c) => CAT[c][0];

// ---------- utilidades ----------
const $ = (s, root = document) => root.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(Infinity)) if (k !== null && k !== undefined && k !== false) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
};
const NS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
};
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d).replace(".", ",");
const pct = (x) => `${Math.round(x * 100)} %`;
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const sum = (a) => a.reduce((s, x) => s + x, 0);
async function json(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }
async function bin(url) { return new Float32Array(await (await fetch(url)).arrayBuffer()); }

// Color divergente: azul (frena) – gris – rojo (empuja). t en [-1, 1].
const div = (t) => {
  const a = Math.min(1, Math.abs(t));
  return a < 0.02 ? "var(--mid)" : `color-mix(in oklab, ${t > 0 ? "var(--pos)" : "var(--neg)"} ${Math.round(a * 100)}%, var(--mid))`;
};

// ---------- tooltip (contenido siempre con nodos de texto) ----------
const tipEl = $("#tip");
function tip(ev, value, label, extra) {
  tipEl.replaceChildren(el("div", { class: "tv" }, value), label ? el("div", { class: "tl" }, label) : null,
    extra ? el("div", { class: "tx" }, extra) : null);
  tipEl.hidden = false;
  const r = ev.target.getBoundingClientRect?.();
  const x = ev.clientX || (r ? r.left + r.width / 2 : 0), y = ev.clientY || (r ? r.top : 0);
  const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
  tipEl.style.left = `${Math.min(window.innerWidth - w - 8, Math.max(8, x + 14))}px`;
  tipEl.style.top = `${y + h + 24 > window.innerHeight ? y - h - 12 : y + 16}px`;
}
const untip = () => { tipEl.hidden = true; };
const hover = (node, f) => {
  node.addEventListener("pointermove", (ev) => tip(ev, ...f()));
  node.addEventListener("pointerleave", untip);
  node.addEventListener("focus", (ev) => tip(ev, ...f()));
  node.addEventListener("blur", untip);
  return node;
};

// ---------- estado de cada categoría (la auditoría) ----------
function status(p, emitted, justified = false) {
  if (emitted && p >= 0.5) return { key: "ok", icon: "✓", label: "Coincide", long: "Se emitió y el texto la respalda" };
  if (!emitted && p >= 0.5 && justified) return { key: "justified", icon: "◇", label: "Hueco justificado", long: "El texto la respalda, pero el propio informe explica por qué no se recomendó" };
  if (!emitted && p >= 0.7) return { key: "gap", icon: "▲", label: "Posible hueco", long: "El texto la respalda con fuerza, pero no se emitió" };
  if (!emitted && p >= 0.5) return { key: "weakgap", icon: "△", label: "Hueco débil", long: "El texto la respalda algo, pero no se emitió" };
  if (emitted && p < 0.3) return { key: "unsupported", icon: "▲", label: "Poco respaldo", long: "Se emitió, pero el texto apenas la respalda" };
  if (emitted) return { key: "partial", icon: "◐", label: "Respaldo parcial", long: "Se emitió; el texto la respalda solo en parte" };
  return { key: "none", icon: "·", label: "No aplica", long: "Ni se emitió ni el texto la respalda" };
}
const stEl = (s) => el("span", { class: `st st-${s.key}`, title: s.long }, el("i", { "aria-hidden": "true" }, s.icon), s.label);
const ALERT_KEYS = ["gap", "unsupported", "weakgap", "partial", "justified"];
// fecha del suceso a partir del título ("Tipo · dd/mm/aaaa · lugar") como número aaaammdd
const dateOf = (x) => { const m = (x.title || "").match(/(\d{2})\/(\d{2})\/(\d{4})/); return m ? +`${m[3]}${m[2]}${m[1]}` : (x.year || 0) * 10000; };
const isJust = (x, c) => (x.justificadas || x.auditoria?.justificadas || []).includes(c);
const isEnglish = (t) => (t.match(/\b(the|and|of|to|in|for|with|be|by|which)\b/gi) || []).length / Math.max(1, t.split(/\s+/).length) > 0.08;
const NO_REC = /no se (?:establecen|establece|emiten|formulan|proponen|estima|considera)[^.]{0,80}?recomend|ninguna recomendaci/i;

// ---------- la auditoría de un informe en dos frases (índice y página del informe) ----------
const lc = (c) => `${c} (${nameOf(c).toLowerCase()})`;
const list = (a) => (a.length <= 1 ? a.join("") : `${a.slice(0, -1).join(", ")} y ${a[a.length - 1]}`);
const WHY = { medida_en_marcha: "la medida ya está prevista o en marcha", proteccion_existente: "ya existe una protección o alternativa",
  circunstancias: "por las circunstancias del suceso", competencia: "corresponde a otro organismo", ya_recomendado: "ya se había recomendado antes" };
function brief(x) {
  const em = x.labels, P = x.proba, H = x.hechos, A = x.auditoria || {};
  const st = CATEGORIES.map((c, k) => ({ c, k, s: status(P[k], em.includes(c), isJust(x, c)).key }));
  const of = (key) => st.filter((r) => r.s === key).map((r) => r.c);
  const gaps = of("gap"), uns = of("unsupported"), just = of("justified");
  const why = [...new Set(x.motivo || (A.motivos || []).map((m) => m.tipo))].filter((m) => WHY[m]);
  const prop = x.propuesta_sin_registrar ?? A.propuesta_sin_registrar;
  const lugar = typeof x.mismo_lugar === "number" ? x.mismo_lugar : (A.mismo_lugar || []).length;
  const pl = (n, one, many) => (n === 1 ? one : many);
  const k = (c) => CATEGORIES.indexOf(c);
  const backed = em.filter((c) => P[k(c)] >= 0.5);
  let s1;
  if (!em.length) {
    s1 = `No emitió recomendaciones${why.length ? ` y lo justifica: ${list(why.map((m) => WHY[m]))}` : " ni da un motivo explícito"}${gaps.length ? `, aunque su texto apunta a ${list(gaps.map(lc))}.` : "."}`;
  } else {
    s1 = `Recomendó sobre ${list(em.map(lc))}`;
    const extra = [];
    if (gaps.length) extra.push(`el texto apunta además a ${list(gaps.map(lc))} sin recomendarla${pl(gaps.length, "", "s")} ni explicar por qué`);
    if (uns.length) extra.push(`${list(uns)} tiene${pl(uns.length, "", "n")} poco apoyo en el texto`);
    if (backed.length === em.length) s1 += extra.length ? `; el texto lo respalda, pero ${extra.join(", y ")}.` : " y el texto lo respalda, sin huecos claros.";
    else if (!backed.length) s1 += `, pero el texto no lo respalda con claridad${extra.length ? `; además, ${extra.join(", y ")}` : ""}.`;
    else s1 += `; el texto respalda ${list(backed)}${extra.length ? `, pero ${extra.join(", y ")}` : ", y el resto solo en parte"}.`;
  }
  let s2 = "";
  const early = H ? backed.filter((c) => H[k(c)] >= 0.5) : [];
  const fromAnalysis = H ? backed.filter((c) => H[k(c)] < 0.5) : [];
  if (prop) s2 = "Conviene revisar la etiqueta: la sección de recomendaciones propone medidas que no figuran en la base de datos europea.";
  else if (just.length) s2 = `El texto también respalda ${list(just.map(lc))}, pero el propio informe explica por qué no se recomendó${lugar ? `; hay ${pl(lugar, "otro suceso", `${lugar} sucesos más`)} en el mismo lugar, así que conviene comprobar si la medida se ejecutó` : ""}.`;
  else if (gaps.length && lugar) s2 = `Hay ${pl(lugar, "otro suceso", `${lugar} sucesos más`)} en el mismo lugar: conviene ver si la medida ya existía o se pidió antes.`;
  else if (gaps.length) s2 = "Es un caso para que lo revise un investigador: el hueco no es un error demostrado.";
  else if (fromAnalysis.length) s2 = `${list(fromAnalysis.map(lc))} ${pl(fromAnalysis.length, "sale", "salen")} del análisis de la investigación${early.length ? `, mientras que ${list(early)} ya se ${pl(early.length, "intuía", "intuían")} con los hechos` : ""}.`;
  else if (early.length) s2 = early.length === em.length ? `${pl(em.length, "La recomendación ya se intuía", "Todas ya se intuían")} con los hechos: es lo habitual en este tipo de suceso.` : `${list(early)} ya se ${pl(early.length, "intuía", "intuían")} con los hechos del suceso.`;
  else if (!em.length && !why.length) s2 = "Para la auditoría, la pregunta es si estaba justificado no recomendar nada.";
  else if (em.length) s2 = "Conviene leer el pasaje principal de cada categoría para ver si el análisis trata ese tema.";
  return [s1, s2];
}
// ---------- datos ----------
const S = { index: null, rep: null, cat: 0, frag: null, method: "ig", sort: { key: "year", dir: -1 }, filters: { q: "", cat: "", alert: "", from: "", to: "" }, removed: new Set() };

async function loadIndex() {
  if (!S.index) S.index = await json("data/indice.json");
  return S.index;
}

// ---------- enrutado ----------
window.addEventListener("hashchange", route);
async function route() {
  untip();
  const h = location.hash.replace(/^#\/?/, "");
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === (h.startsWith("analizar") ? "analizar" : h ? "" : "indice")));
  const app = $("#app");
  try {
    if (h.startsWith("informe/")) {
      const id = decodeURIComponent(h.slice(8).split("/")[0]);
      if (!S.rep || S.rep.id !== id) {
        app.replaceChildren(el("p", {}, el("span", { class: "spinner" }), "Cargando el informe…"));
        S.rep = { ...(await json(`data/informes/${id}.json`)), kind: "corpus" };
        S.cat = defaultCat(S.rep); S.frag = null; S.removed = new Set();
      }
      renderReport();
      window.scrollTo(0, 0);
    } else if (h.startsWith("analizar")) {
      if (S.rep?.kind === "upload" && h === "analizar/resultado") { renderReport(); window.scrollTo(0, 0); } else renderUpload();
    } else {
      await loadIndex(); renderIndex();
    }
  } catch (e) {
    app.replaceChildren(el("div", { class: "card" }, el("h2", {}, "No se ha podido cargar"), el("p", {}, String(e.message || e))));
  }
}
const defaultCat = (R) => {
  // la categoría con la alerta más clara; si no hay, la más respaldada
  const st = R.proba.map((p, k) => status(p, R.labels.includes(CATEGORIES[k]), isJust(R, CATEGORIES[k])).key);
  const k = st.findIndex((s) => s === "gap" || s === "unsupported");
  return k >= 0 ? k : R.proba.indexOf(Math.max(...R.proba));
};

// =====================================================================================================
// ÍNDICE
// =====================================================================================================
function alertsOf(x) {
  return CATEGORIES.map((c, k) => ({ c, s: status(x.proba[k], x.labels.includes(c), isJust(x, c)) })).filter((a) => ALERT_KEYS.includes(a.s.key));
}

function renderIndex() {
  const I = S.index;
  const withGap = I.filter((x) => alertsOf(x).some((a) => a.s.key === "gap")).length;
  const withUns = I.filter((x) => alertsOf(x).some((a) => a.s.key === "unsupported")).length;
  const reit = I.filter((x) => x.reiteraciones > 0).length;
  const justN = I.filter((x) => alertsOf(x).some((a) => a.s.key === "justified")).length;
  const noRec = I.filter((x) => x.sin_recomendaciones);
  const noRecNoWhy = noRec.filter((x) => !x.motivo?.some((m) => m !== "sin_motivo")).length;
  const propN = I.filter((x) => x.propuesta_sin_registrar).length;
  const years = [...new Set(I.map((x) => x.year))].sort();
  // de lo emitido y respaldado por el texto, ¿cuánto se intuía ya solo con los hechos?
  const backedEm = I.flatMap((x) => x.hechos ? x.labels.map((c) => CATEGORIES.indexOf(c)).filter((k) => x.proba[k] >= 0.5).map((k) => x.hechos[k] >= 0.5) : []);
  const earlyN = backedEm.filter(Boolean).length;

  const f = S.filters;
  const search = el("input", { type: "search", placeholder: "Buscar por lugar, tipo de suceso o identificador…", value: f.q, "aria-label": "Buscar" });
  const catSel = el("select", { "aria-label": "Categoría" }, el("option", { value: "" }, "Todas las categorías"),
    CATEGORIES.map((c) => el("option", { value: c, selected: f.cat === c }, `${c} · ${nameOf(c)}`)));
  const alertSel = el("select", { "aria-label": "Alertas" },
    [["", "Todas las alertas"], ["gap", "Con posible hueco sin justificar"], ["justified", "Con hueco justificado en el informe"], ["unsupported", "Con recomendación de poco respaldo"],
      ["norec", "Sin recomendaciones"], ["norec-nowhy", "Sin recomendaciones ni motivo explícito"], ["prop", "Posible error de etiqueta"], ["place", "Con otro suceso en el mismo lugar"],
      ["any", "Con alguna alerta"], ["clean", "Sin alertas"], ["reit", "Con reiteraciones"]]
      .map(([v, t]) => el("option", { value: v, selected: f.alert === v }, t)));
  const fromSel = el("select", { "aria-label": "Desde el año" }, el("option", { value: "" }, "Desde"), years.map((y) => el("option", { value: y, selected: String(f.from) === String(y) }, y)));
  const toSel = el("select", { "aria-label": "Hasta el año" }, el("option", { value: "" }, "Hasta"), years.map((y) => el("option", { value: y, selected: String(f.to) === String(y) }, y)));
  const count = el("span", { class: "count" });
  const tbody = el("tbody");
  const head = el("tr");
  const thead = el("thead", {}, head);

  function drawHead() {
    head.replaceChildren(...[["year", "Fecha"], ["title", "Suceso y lugar"], ["labels", "Emitidas"], ["exp", "El texto respalda"], ["alerts", "Alertas"]].map(([k, t]) => el("th", { scope: "col" },
      ["year", "alerts"].includes(k) ? el("button", { onclick: () => { S.sort = { key: k, dir: S.sort.key === k ? -S.sort.dir : -1 }; draw(); } }, t, S.sort.key === k ? (S.sort.dir < 0 ? " ↓" : " ↑") : "") : t)));
  }
  function draw() {
    drawHead();
    Object.assign(f, { q: search.value.trim().toLowerCase(), cat: catSel.value, alert: alertSel.value, from: fromSel.value, to: toSel.value });
    const rows = I.filter((x) => {
      if (f.q && !(`${x.id} ${x.title}`.toLowerCase().includes(f.q))) return false;
      if (f.cat && !x.labels.includes(f.cat) && x.proba[CATEGORIES.indexOf(f.cat)] < 0.5) return false;
      if (f.from && x.year < +f.from) return false;
      if (f.to && x.year > +f.to) return false;
      const al = alertsOf(x);
      if (f.alert === "gap" && !al.some((a) => a.s.key === "gap")) return false;
      if (f.alert === "unsupported" && !al.some((a) => a.s.key === "unsupported")) return false;
      if (f.alert === "justified" && !al.some((a) => a.s.key === "justified")) return false;
      if (f.alert === "norec" && !x.sin_recomendaciones) return false;
      if (f.alert === "norec-nowhy" && !(x.sin_recomendaciones && !x.motivo?.some((m) => m !== "sin_motivo"))) return false;
      if (f.alert === "prop" && !x.propuesta_sin_registrar) return false;
      if (f.alert === "place" && !x.mismo_lugar) return false;
      if (f.alert === "any" && !al.length) return false;
      if (f.alert === "clean" && al.length) return false;
      if (f.alert === "reit" && !x.reiteraciones) return false;
      return true;
    });
    const sev = (x) => alertsOf(x).reduce((s, a) => s + ({ gap: 3, unsupported: 3, weakgap: 1, partial: 1 }[a.s.key] || 0), 0);
    rows.sort((a, b) => S.sort.dir * (S.sort.key === "alerts" ? sev(a) - sev(b) || a.year - b.year : a.year - b.year || a.id.localeCompare(b.id)));
    count.textContent = `${rows.length} de ${I.length} informes`;
    tbody.replaceChildren(...rows.map((x) => {
      const [kind, date, ...place] = x.title.split(" · ");
      const exp = CATEGORIES.filter((c, k) => x.proba[k] >= 0.5);
      const al = alertsOf(x).filter((a) => ["gap", "unsupported", "justified"].includes(a.s.key));
      const go = () => { location.hash = `#/informe/${x.id}`; };
      return el("tr", { tabindex: 0, onclick: go, onkeydown: (e) => { if (e.key === "Enter") go(); } },
        el("td", { class: "num" }, date || x.year),
        el("td", { class: "t-title" }, el("div", {}, kind), el("div", { class: "muted" }, place.join(" · ")),
          el("small", {}, x.id, x.split === "test" ? " · 2016+" : x.split === "angrois" ? " · caso de estudio" : ""),
          el("p", { class: "brief" }, brief(x).join(" "))),
        el("td", {}, el("div", { class: "chips" }, x.labels.length ? x.labels.map((c) => el("span", { class: "chip on", title: nameOf(c) }, c)) : el("span", { class: "fine" }, "ninguna"))),
        el("td", {}, el("div", { class: "chips" }, exp.length ? exp.map((c) => el("span", { class: "chip exp", title: `${nameOf(c)}: ${fmt(x.proba[CATEGORIES.indexOf(c)])}` }, c)) : el("span", { class: "fine" }, "ninguna"))),
        el("td", {}, el("div", { class: "alerts" },
          al.length ? al.map((a) => el("span", {}, stEl(a.s), " ", el("span", { class: "chip", title: nameOf(a.c) }, a.c))) : el("span", { class: "st st-ok" }, el("i", { "aria-hidden": "true" }, "✓"), "Sin alertas"),
          x.propuesta_sin_registrar ? el("span", { class: "st st-unsupported" }, el("i", { "aria-hidden": "true" }, "▲"), "Posible error de etiqueta") : null,
          x.sin_recomendaciones ? el("span", { class: "fine" }, x.motivo?.some((m) => m !== "sin_motivo") ? "Sin recomendaciones, con motivo" : "Sin recomendaciones ni motivo explícito") : null,
          x.mismo_lugar ? el("span", { class: "fine" }, `⌖ ${x.mismo_lugar} suceso${x.mismo_lugar > 1 ? "s" : ""} más en el mismo lugar`) : null,
          x.reiteraciones ? el("span", { class: "fine" }, `↻ reitera medidas anteriores (${x.reiteraciones})`) : null)));
    }));
  }
  [search, catSel, alertSel, fromSel, toSel].forEach((n) => n.addEventListener("input", draw));

  $("#app").replaceChildren(
    el("h1", {}, "Auditoría de los informes de la CIAF"),
    el("p", { class: "lead" }, "Para cada informe de investigación: qué recomendaciones de seguridad respalda su texto (hechos, análisis y causas) y cuáles se emitieron. Las diferencias son alertas para revisar. Un ",
      el("b", {}, "posible hueco"), " es una categoría que el texto respalda con fuerza y no se recomendó; una recomendación con ", el("b", {}, "poco respaldo"),
      " se emitió aunque el texto apenas trata ese tema. Cada informe lo analiza un modelo que no lo vio al entrenar."),
    el("div", { class: "tiles" },
      tile(I.length, "informes analizados", `${Math.min(...years)}–${Math.max(...years)}`),
      tile(withGap, "con algún posible hueco sin justificar", "categoría respaldada (p ≥ 0,7) sin recomendación ni motivo"),
      tile(justN, "con huecos que el propio informe justifica", "p. ej., «la supresión del paso a nivel está en marcha»"),
      tile(withUns, "con alguna recomendación de poco respaldo", "emitida con p < 0,3"),
      tile(noRec.length, "no emiten ninguna recomendación", `${noRecNoWhy} sin un motivo explícito`),
      tile(propN, "posibles errores de etiqueta", "la sección propone medidas que no figuran en la base europea"),
      backedEm.length ? tile(`${Math.round((100 * earlyN) / backedEm.length)} %`, "de lo recomendado y respaldado ya se intuía con los hechos", `${backedEm.length - earlyN} recomendaciones solo se explican por el análisis`) : null,
      tile(reit, "reiteran o insisten en medidas anteriores", "posible señal de que no se aplicaron a tiempo")),
    el("div", { class: "filters" }, search, catSel, alertSel, fromSel, toSel, count),
    el("div", { class: "table-wrap" }, el("table", {}, el("caption", { class: "sr-only" }, "Informes de la CIAF"), thead, tbody)));
  draw();
}
const tile = (n, l, s) => el("div", { class: "tile" }, el("div", { class: "big num" }, n), el("div", { class: "lbl" }, l), s ? el("div", { class: "fine" }, s) : null);

// =====================================================================================================
// INFORME
// =====================================================================================================
function renderReport() {
  const R = S.rep;
  const [kind, date, ...place] = R.title.split(" · ");
  const who = R.kind === "upload" ? "Analizado en tu navegador con el modelo entrenado con todos los informes"
    : R.model === "principal" ? "Analizado por el modelo principal (entrenado con 2006–2015), que no vio este informe"
      : `Analizado por validación cruzada (${R.model}): un modelo entrenado con los demás informes de 2006–2015`;
  const sections = [["resumen", "Resumen"], ["prediccion", "Qué respalda el texto"], ["evidencia", "Dónde está la evidencia"], ["puntuacion", "Por qué esta puntuación"],
    ["ysi", "¿Y si…?"], ["palabras", "Palabras"], ...(R.recs?.length || R.auditoria?.motivos?.length ? [["recs", R.labels.length ? "Recomendaciones emitidas" : "Por qué no se recomendó"]] : []), ["parecidos", "Informes parecidos"], ["texto", "Texto completo"]];

  $("#app").replaceChildren(
    el("div", { class: "r-head" },
      el("a", { class: "back", href: R.kind === "upload" ? "#/analizar" : "#/" }, R.kind === "upload" ? "← Analizar otro informe" : "← Todos los informes"),
      el("h1", {}, kind, date ? el("span", { class: "muted", style: "font-weight:400" }, ` · ${date}`) : null),
      el("div", { class: "meta" }, place.length ? el("span", {}, place.join(" · ")) : null, R.id ? el("span", { class: "num" }, R.id) : null,
        el("span", {}, `${R.chunks.length} fragmentos de 200 palabras`), el("span", { class: "badge" }, who),
        R.split === "angrois" ? el("span", { class: "badge warn" }, "Caso de estudio: fuera del entrenamiento") : null,
        R.url ? el("a", { href: R.url, target: "_blank", rel: "noopener" }, "PDF original ↗") : null)),
    el("nav", { class: "local-nav", "aria-label": "Secciones del análisis" }, sections.map(([id, t]) => el("a", { href: `#${id}`, onclick: (e) => { e.preventDefault(); $(`#${id}`).scrollIntoView({ behavior: "smooth" }); } }, t))),
    ...["resumen", "prediccion", "evidencia", "puntuacion", "ysi", "palabras", "recs", "parecidos", "texto"].map((id) => el("div", { id })));
  drawAll();
}

function drawAll() {
  drawSummary(); drawPrediction(); drawEvidence(); drawScore(); drawWhatIf(); drawWords(); drawRecs(); drawSimilar(); drawText();
}
function selectCat(k, scrollTo) {
  S.cat = k; S.frag = null;
  drawPrediction(); drawEvidence(); drawScore(); drawWhatIf(); drawWords(); drawSimilar(); drawText();
  if (scrollTo) $(`#${scrollTo}`).scrollIntoView({ behavior: "smooth" });
}
function openFrag(i) {
  S.frag = i; drawText(); drawWords();
  $(`#frag-${i}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
}
function recompute() { drawPrediction(); drawEvidence(); drawScore(); drawText(); }

const card = (id, step, title, lead, ...body) => $(`#${id}`).replaceChildren(el("section", { class: "card", "aria-labelledby": `h-${id}` },
  el("div", { class: "card-head" }, el("h2", { id: `h-${id}` }, step ? el("span", { class: "step" }, step) : null, title)), lead ? el("p", { class: "lead" }, lead) : null, ...body));
const catPicker = () => el("div", { class: "cat-pick", role: "radiogroup", "aria-label": "Categoría" }, el("span", { class: "lbl" }, "Categoría:"),
  CATEGORIES.map((c, k) => el("button", { class: `cbtn${k === S.cat ? " active" : ""}`, role: "radio", "aria-checked": String(k === S.cat), onclick: () => selectCat(k) }, el("b", {}, c), nameOf(c))));
const fragLabel = (R, i) => `Fragmento ${i + 1}${R.sections?.[i] ? ` · ${R.sections[i]}` : ""}`;
const snippet = (R, i, n = 30) => R.chunks[i].w.slice(0, n).join(" ") + (R.chunks[i].w.length > n ? "…" : "");
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);

// ---------- Resumen de auditoría ----------
function drawSummary() {
  const R = S.rep;
  const rows = CATEGORIES.map((c, k) => {
    const emitted = R.labels.includes(c), p = R.proba[k];
    const top = argmax(R.contrib.map((r) => r[k]));
    const cf = minimalCounterfactual(R.contrib, R.b, k, Math.max(1, R.chunks.length - 1));
    return { c, k, emitted, p, h: R.hechos?.[k], s: status(p, emitted, isJust(R, c)), top, cf };
  });
  const A = R.auditoria || { motivos: [], mismo_lugar: [] };
  const why = A.motivos.filter((m) => m.tipo !== "sin_motivo");
  // precedentes: informes anteriores, del mismo lugar o parecidos, que sí recibieron la categoría
  const earlier = [...(A.mismo_lugar || []).map((x) => ({ ...x, how: "mismo lugar" })), ...(R.similar || []).map((x) => ({ ...x, how: "parecido" }))]
    .filter((x) => R.year && dateOf(x) < dateOf(R));
  const precedent = (c) => earlier.find((x) => x.labels.includes(c));
  const emittedN = rows.filter((r) => r.emitted).length;
  const ok = rows.filter((r) => r.s.key === "ok"), gaps = rows.filter((r) => r.s.key === "gap"), uns = rows.filter((r) => r.s.key === "unsupported");
  const backed = rows.filter((r) => r.p >= 0.5);

  let verdict;
  if (R.kind === "upload") verdict = `El texto respalda sobre todo ${backed.map((r) => `${r.c} (${nameOf(r.c).toLowerCase()})`).join(", ") || "ninguna categoría con claridad"}.`;
  else if (!emittedN) verdict = `Este informe no emitió recomendaciones${why.length ? `, y explica por qué (${[...new Set(why.map((m) => m.etiqueta.toLowerCase()))].join("; ")}).` : " ni explica por qué."}`;
  else verdict = `El texto respalda ${ok.length} de las ${emittedN} categorías de recomendación emitidas.`;
  const extra = [];
  if (gaps.length) extra.push(`${gaps.length === 1 ? "Hay un posible hueco" : `Hay ${gaps.length} posibles huecos`}: ${gaps.map((r) => `${r.c} ${nameOf(r.c)} (${fmt(r.p)})`).join(", ")}.`);
  if (uns.length) extra.push(`${uns.map((r) => `${r.c} ${nameOf(r.c)}`).join(", ")} se emiti${uns.length > 1 ? "eron" : "ó"} con poco respaldo en el texto.`);
  const just = rows.filter((r) => r.s.key === "justified");
  if (just.length) extra.push(`${just.map((r) => r.c).join(", ")}: el texto la${just.length > 1 ? "s" : ""} respalda, pero el informe justifica no recomendarla${just.length > 1 ? "s" : ""}.`);
  if (A.propuesta_sin_registrar) extra.push("Posible error de etiqueta: la sección de recomendaciones propone medidas que no figuran en la base de datos europea.");
  if (!gaps.length && !uns.length && !just.length && !A.propuesta_sin_registrar && R.kind !== "upload") extra.push("Sin alertas fuertes.");

  const facts = [];
  if (why.length) facts.push(["Por qué no se recomendó (según el informe)", el("span", {}, why.slice(0, 2).map((m, q) => [q ? el("br") : null, el("b", { style: "display:inline;text-transform:none;letter-spacing:0;color:var(--ink);font-size:.86rem" }, `${m.etiqueta}: `), `«${m.texto}»`]))]);
  else if (A.sin_recomendaciones && A.motivos.length) facts.push(["Por qué no se recomendó", "El informe dice que no se establecen recomendaciones, pero no da un motivo explícito. Para la auditoría, la pregunta es si está justificado no recomendar nada."]);
  if (why.some((m) => m.tipo === "medida_en_marcha")) {
    const later = (A.mismo_lugar || []).filter((x) => dateOf(x) > dateOf(R));
    facts.push(["Seguimiento", el("span", {}, "El informe da por prevista o en marcha una medida. La AITAT puede comprobar si se ejecutó.",
      later.length ? [" ", el("b", { style: "display:inline;text-transform:none;letter-spacing:0;color:var(--serious);font-size:.86rem" }, `Hubo ${later.length} suceso${later.length > 1 ? "s" : ""} posterior${later.length > 1 ? "es" : ""} en el mismo lugar: `),
        later.map((x, q) => [q ? ", " : "", el("a", { href: `#/informe/${x.id}` }, `${x.id} (${x.year})`)]), "."] : " No hay sucesos posteriores en el mismo lugar en el archivo.")]);
  }
  if (A.propuesta_sin_registrar) facts.push(["Posible error de etiqueta", "La sección de recomendaciones contiene propuestas («se recomienda…») pero el informe no tiene ninguna recomendación en la base de datos europea. Las categorías emitidas podrían estar incompletas: revísese la etiqueta antes de leer las alertas."]);
  if (A.mismo_lugar?.length) facts.push(["Mismo lugar", el("span", {}, `${A.mismo_lugar.length} suceso${A.mismo_lugar.length > 1 ? "s" : ""} más en el archivo: `,
    A.mismo_lugar.map((x, q) => [q ? ", " : "", el("a", { href: `#/informe/${x.id}` }, `${x.id} (${x.year}${x.labels.length ? `, ${x.labels.join(" ")}` : ", sin recomendaciones"})`)]))]);
  gaps.forEach((r) => { const pr = precedent(r.c); if (pr) facts.push([`Precedente para ${r.c}`, el("span", {}, `Un informe ${pr.how === "mismo lugar" ? "del mismo lugar" : "parecido"} y anterior ya recibió ${r.c}: `, el("a", { href: `#/informe/${pr.id}` }, `${pr.id} (${pr.year})`), ". Puede que la medida ya existiera; conviene comprobarlo antes de darlo por hueco.")]); });
  if (backed.length) {
    const fragile = backed.filter((r) => r.cf.flipped && r.cf.removed.length <= 2);
    const minRemove = Math.min(...backed.map((r) => (r.cf.flipped ? r.cf.removed.length : R.chunks.length)));
    facts.push(["Robustez", fragile.length
      ? `${fragile.map((r) => `${r.c} deja de respaldarse quitando ${r.cf.removed.length} fragmento${r.cf.removed.length > 1 ? "s" : ""}`).join("; ")}: depende de muy poco texto, conviene leer esos pasajes.`
      : `Ninguna categoría respaldada depende de un pasaje suelto: hay que quitar al menos ${minRemove} de ${R.chunks.length} fragmentos para que cambie alguna.`]);
    const secCount = {};
    backed.forEach((r) => { const s = R.sections?.[r.top]; if (s) secCount[s] = (secCount[s] || 0) + 1; });
    if (Object.keys(secCount).length) facts.push(["Dónde está la evidencia", `El pasaje que más respalda cada categoría está en: ${Object.entries(secCount).map(([s, n]) => `${s} (${n})`).join(", ")}.`]);
  }
  if (R.similar?.length) {
    const share = (c) => R.similar.filter((x) => x.labels.includes(c)).length;
    const gapNote = gaps.map((r) => `${share(r.c)} de ${R.similar.length} recibieron ${r.c}`).join("; ");
    facts.push(["Informes parecidos", `El más parecido es ${R.similar[0].id} (${R.similar[0].year}, similitud ${fmt(R.similar[0].sim)}).${gapNote ? ` De los parecidos, ${gapNote}.` : ""}`]);
  }
  if (R.hechos && emittedN) {
    const early = rows.filter((r) => r.emitted && r.p >= 0.5 && r.h >= 0.5).map((r) => r.c);
    const late = rows.filter((r) => r.emitted && r.p >= 0.5 && r.h < 0.5).map((r) => r.c);
    if (early.length || late.length) facts.push(["¿Se intuía con los hechos?", `${early.length ? `${list(early)}: sí, un modelo que solo lee el resumen y los hechos ya ${early.length > 1 ? "las" : "la"} respalda (típico del tipo de suceso).` : ""}${early.length && late.length ? " " : ""}${late.length ? `${list(late)}: no, solo aparece${late.length > 1 ? "n" : ""} al leer el análisis y las causas; es la parte que aporta la investigación.` : ""}`]);
  }
  if (R.reiteraciones?.length) facts.push(["Reiteraciones", `El informe reitera o insiste en recomendaciones o medidas anteriores (${R.reiteraciones.length} menciones): posible señal de que no se aplicaron a tiempo.`]);
  if (R.llm) {
    const agree = CATEGORIES.filter((c, k) => (R.llm.proba[k] >= 0.5) === (R.proba[k] >= 0.5)).length;
    facts.push(["Segunda opinión (LLM)", `Un modelo de lenguaje que leyó el informe coincide en ${agree} de 7 categorías. Su justificación no es verificable: úsese solo como contraste.`]);
  }

  const goCat = (r) => selectCat(r.k, "evidencia");
  const table = el("table", { class: "sum-table" },
    el("thead", {}, el("tr", {}, ["Categoría", "Emitida", "Respaldo en el texto", ...(R.hechos ? ["Solo con los hechos"] : []), "Estado", "Pasaje principal", "Robustez"].map((t) => el("th", { scope: "col" }, t)))),
    el("tbody", {}, rows.map((r) => el("tr", { tabindex: 0, onclick: () => goCat(r), onkeydown: (e) => { if (e.key === "Enter") goCat(r); } },
      el("td", {}, el("b", { class: "num" }, r.c), " ", nameOf(r.c)),
      el("td", {}, r.emitted ? "Sí" : "No"),
      el("td", { class: "num" }, el("span", { class: "pbar", "aria-hidden": "true" }, el("span", { style: `width:${r.p * 100}%` })), fmt(r.p)),
      R.hechos ? el("td", { class: "num fine", title: "Probabilidad de un modelo que solo lee el resumen y los hechos (lo que se sabe en los primeros días)" }, fmt(r.h)) : null,
      el("td", {}, stEl(r.s)),
      el("td", {}, r.p >= 0.3 || r.emitted ? el("button", { class: "linkbtn", onclick: (e) => { e.stopPropagation(); selectCat(r.k); openFrag(r.top); } }, fragLabel(R, r.top)) : el("span", { class: "fine" }, "–")),
      el("td", { class: "fine" }, r.p >= 0.5 ? (r.cf.flipped ? `cambia al quitar ${r.cf.removed.length} de ${R.chunks.length}` : "no cambia") : "–")))));

  card("resumen", "", "Resumen de auditoría", null,
    R.kind === "upload" ? null : el("p", { class: "brief-lead" }, el("b", {}, "En dos frases. "), brief(R).join(" ")),
    el("div", { class: "verdict" }, verdict, " ", extra.join(" ")),
    el("div", { style: "overflow-x:auto" }, table),
    el("div", { class: "facts" }, facts.map(([t, x]) => el("div", { class: "fact" }, el("b", {}, t), x))),
    el("p", { class: "caveat" }, "Cómo leerlo: el «respaldo en el texto» es la probabilidad que da el modelo a cada categoría leyendo solo hechos, análisis y causas. ",
      "«Solo con los hechos» es la misma probabilidad con un modelo que solo lee resumen y hechos: si ya es alta, la recomendación era previsible por el tipo de suceso. ",
      "Un posible hueco no es un error demostrado, sino un caso para que lo revise un investigador. La herramienta explica el texto, no las causas del accidente."));
  $("#resumen > section").classList.add("summary");
}

// ---------- 1. Qué respalda el texto ----------
const currentProba = () => (S.removed.size ? probaWithout(S.rep.contrib, S.rep.b, S.removed) : S.rep.proba);
function drawPrediction() {
  const R = S.rep, P = currentProba();
  const rows = CATEGORIES.map((c, k) => {
    const emitted = R.labels.includes(c);
    const b = el("button", { class: `prow${k === S.cat ? " active" : ""}`, onclick: () => selectCat(k), "aria-pressed": String(k === S.cat) },
      el("span", { class: "nm" }, el("b", {}, c), nameOf(c)),
      el("span", { class: "ptrack", "aria-hidden": "true" }, el("span", { class: "bg" }), el("span", { class: "fill", style: `width:${P[k] * 100}%` }), el("span", { class: "t50" }),
        R.llm ? el("span", { class: "llm", style: `left:${R.llm.proba[k] * 100}%` }) : null),
      el("span", { class: "val" }, el("span", { class: "num" }, fmt(P[k])), emitted ? el("span", { class: "mark-emit" }, "emitida") : null));
    return hover(b, () => [fmt(P[k]), `${c} · ${nameOf(c)}`, `${status(P[k], emitted, isJust(R, c)).long}.${R.llm ? ` Segunda opinión (LLM): ${fmt(R.llm.proba[k])}.` : ""}${S.removed.size ? ` Sin los fragmentos quitados; con el informe completo, ${fmt(R.proba[k])}.` : ""}`]);
  });
  card("prediccion", "1", "Qué recomendaciones respalda el texto",
    "Probabilidad de cada categoría según el texto. La línea discontinua marca 0,5: por encima, el modelo esperaría una recomendación de ese tipo. Pulsa una categoría para ver su evidencia.",
    el("div", { class: "prob-rows" }, rows),
    el("div", { class: "legend" }, el("span", {}, el("span", { class: "sw", style: "background:var(--accent)" }), "Respaldo en el texto"),
      el("span", {}, el("span", { class: "mark-emit" }, "emitida"), " se emitió de verdad"),
      R.llm ? el("span", {}, el("span", { class: "sw", style: "border:2px solid var(--ink);transform:rotate(45deg);width:9px;height:9px;background:var(--surface)" }), "Segunda opinión de un LLM") : null,
      S.removed.size ? el("span", {}, `Calculado sin ${S.removed.size} fragmento(s) · `, el("button", { class: "linkbtn", onclick: () => { S.removed.clear(); recompute(); } }, "restaurar")) : null));
}

// ---------- 2. Dónde está la evidencia ----------
function drawEvidence() {
  const R = S.rep, n = R.chunks.length, k = S.cat;
  const avail = Math.max(600, Math.min(1120, $("#app").clientWidth - 48));
  const left = 176, cw = Math.max(3, (avail - left) / n), rowH = 22, top = R.sections ? 22 : 4;
  const H = top + rowH * 7 + 24;
  const svg = sv("svg", { width: left + cw * n, height: H, role: "img", "aria-label": `Contribución de cada uno de los ${n} fragmentos a cada categoría` });
  if (R.sections) {
    let s0 = 0;
    for (let i = 1; i <= n; i++) {
      if (i === n || R.sections[i] !== R.sections[s0]) {
        svg.append(sv("rect", { x: left + s0 * cw, y: 2, width: Math.max(1, (i - s0) * cw - 2), height: 14, rx: 3, fill: "var(--surface-2)" }));
        if ((i - s0) * cw > 48) svg.append(sv("text", { x: left + s0 * cw + 5, y: 13, "font-size": 10.5 }, R.sections[s0]));
        s0 = i;
      }
    }
  }
  const gap = cw > 5 ? 1 : 0;
  CATEGORIES.forEach((c, j) => {
    const col = R.contrib.map((r) => r[j]);
    const mx = Math.max(...col.map(Math.abs)) || 1;
    const y = top + j * rowH;
    svg.append(sv("text", { x: 0, y: y + 15, class: j === k ? "lbl-strong" : "" }, `${c} ${nameOf(c)}`));
    col.forEach((v, i) => {
      const r = sv("rect", { x: left + i * cw, y: y + 2, width: Math.max(1, cw - gap), height: rowH - 4, rx: cw > 7 ? 2 : 0, fill: div(v / mx), opacity: S.removed.has(i) ? 0.15 : 1,
        style: "cursor:pointer", onclick: () => { if (j !== S.cat) selectCat(j); openFrag(i); } });
      hover(r, () => [`${v >= 0 ? "+" : ""}${fmt(v, 3)}`, `${fragLabel(R, i)} → ${c}`, snippet(R, i, 26)]);
      svg.append(r);
    });
    if (j === k) svg.append(sv("rect", { x: left - 3, y: y, width: cw * n + 4, height: rowH, fill: "none", stroke: "var(--accent)", "stroke-width": 2, rx: 4, "pointer-events": "none" }));
  });
  svg.append(sv("text", { x: left, y: H - 4, "font-size": 10.5 }, "← inicio del informe"), sv("text", { x: left + cw * n, y: H - 4, "text-anchor": "end", "font-size": 10.5 }, "final →"));

  const col = R.contrib.map((r) => r[k]);
  const order = col.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const totalPos = sum(col.filter((v) => v > 0));
  const top3 = sum(order.slice(0, 3).map((x) => Math.max(0, x[0])));
  const fr = (list) => list.map(([v, i]) => hover(el("button", { class: "frag-row", onclick: () => openFrag(i) },
    el("span", {}, el("div", {}, `Fragmento ${i + 1}`), el("div", { class: "sec-tag" }, R.sections?.[i] || "")),
    el("span", { class: "v" }, `${v >= 0 ? "+" : ""}${fmt(v, 3)}`), el("span", { class: "snip" }, snippet(R, i, 40))), () => [`${v >= 0 ? "+" : ""}${fmt(v, 3)}`, fragLabel(R, i), "Pulsa para leerlo entero"]));

  card("evidencia", "2", "Dónde está la evidencia",
    "Cada casilla es un fragmento de 200 palabras, en orden de lectura. Rojo: el fragmento empuja hacia la categoría más que un fragmento típico; azul: la frena. La suma exacta de cada fila, más una constante, es la puntuación de la categoría (escala de color por fila). Pulsa una casilla para leer el fragmento.",
    catPicker(),
    el("div", { class: "heat-wrap" }, svg),
    el("div", { class: "legend" }, "frena", el("span", { class: "ramp" }), "empuja"),
    el("div", { class: "grid2", style: "margin-top:14px" },
      el("div", {}, el("h3", {}, `Lo que más respalda ${CATEGORIES[k]} (${nameOf(CATEGORIES[k]).toLowerCase()})`),
        totalPos > 0 ? el("p", { class: "fine" }, `Los 3 primeros aportan el ${pct(top3 / totalPos)} del empuje a favor: la evidencia está ${top3 / totalPos > 0.5 ? "concentrada en pocos pasajes" : "repartida por el informe"}.`) : null,
        el("div", { class: "top-frags" }, fr(order.slice(0, 5)))),
      el("div", {}, el("h3", {}, "Lo que más la frena"), el("div", { class: "top-frags" }, fr(order.slice(-3).reverse())))));
}

// ---------- 3. Por qué esta puntuación: cascada ----------
function drawScore() {
  const R = S.rep, k = S.cat, n = R.chunks.length;
  const col = R.contrib.map((v, i) => [v[k], i]).filter(([, i]) => !S.removed.has(i));
  const scale = n / col.length; // al quitar fragmentos se recalcula la media (contrafactual exacto)
  const sorted = [...col].sort((a, b) => b[0] - a[0]);
  const posTop = sorted.filter(([v]) => v > 0).slice(0, 5), negTop = sorted.filter(([v]) => v < 0).slice(-3).reverse();
  const used = new Set([...posTop, ...negTop].map(([, i]) => i));
  const restPos = sum(col.filter(([v, i]) => v > 0 && !used.has(i)).map(([v]) => v)), restNeg = sum(col.filter(([v, i]) => v < 0 && !used.has(i)).map(([v]) => v));
  const steps = [["Informe típico (constante)", R.b[k], "base"],
    ...posTop.map(([v, i]) => [fragLabel(R, i), v * scale, i]), ["Resto de fragmentos a favor", restPos * scale, "rest"],
    ...negTop.map(([v, i]) => [fragLabel(R, i), v * scale, i]), ["Resto de fragmentos en contra", restNeg * scale, "rest"]];
  let acc = 0;
  const bars = steps.map(([label, v, tag]) => { const a = tag === "base" ? 0 : acc; acc = tag === "base" ? v : acc + v; return { label, v, a, b: acc, tag }; });
  const final = acc;
  const xs = [0, ...bars.flatMap((b) => [b.a, b.b])];
  const lo = Math.min(...xs) - 0.4, hi = Math.max(...xs) + 0.4;
  const W = Math.max(560, Math.min(920, $("#app").clientWidth - 60)), left = 236, right = 76, rowH = 26;
  const X = (x) => left + ((x - lo) / (hi - lo)) * (W - left - right);
  const H = rowH * (bars.length + 1) + 30;
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": `Cascada de la puntuación de ${CATEGORIES[k]}` });
  svg.append(sv("line", { x1: X(0), x2: X(0), y1: 0, y2: H - 20, class: "thr" }), sv("text", { x: X(0) + 4, y: H - 6, "font-size": 10.5 }, "umbral (p = 0,5)"));
  bars.forEach((b, j) => {
    const y = j * rowH + 4;
    svg.append(sv("text", { x: left - 8, y: y + 15, "text-anchor": "end" }, b.label));
    const fill = b.tag === "base" ? "var(--ink-3)" : b.v >= 0 ? "var(--pos)" : "var(--neg)";
    const isFrag = typeof b.tag === "number";
    const r = sv("rect", { x: X(Math.min(b.a, b.b)), y: y + 4, width: Math.max(2, Math.abs(X(b.b) - X(b.a))), height: rowH - 10, rx: 3, fill, style: isFrag ? "cursor:pointer" : "",
      onclick: isFrag ? () => openFrag(b.tag) : null });
    hover(r, () => [`${b.v >= 0 ? "+" : ""}${fmt(b.v, 3)}`, b.label, isFrag ? snippet(R, b.tag, 26) : b.tag === "base" ? "Puntuación de un informe hecho de fragmentos típicos." : "Suma de los demás fragmentos."]);
    svg.append(sv("rect", { x: left, y, width: W - left - right, height: rowH, class: "hit", onpointermove: (ev) => tip(ev, `${b.v >= 0 ? "+" : ""}${fmt(b.v, 3)}`, b.label, isFrag ? snippet(R, b.tag, 26) : ""), onpointerleave: untip, onclick: isFrag ? () => openFrag(b.tag) : null }), r);
    if (j < bars.length - 1) svg.append(sv("line", { x1: X(b.b), x2: X(b.b), y1: y + rowH - 6, y2: y + rowH + 4, stroke: "var(--ink-3)" }));
  });
  const yF = bars.length * rowH + 4;
  svg.append(sv("text", { x: left - 8, y: yF + 15, "text-anchor": "end", class: "lbl-strong" }, "Puntuación final"),
    sv("rect", { x: Math.min(X(0), X(final)), y: yF + 4, width: Math.max(2, Math.abs(X(final) - X(0))), height: rowH - 10, rx: 3, fill: "var(--accent)" }),
    sv("text", { x: X(final) + (final >= 0 ? 6 : -6), y: yF + 15, "text-anchor": final >= 0 ? "start" : "end", class: "lbl-strong" }, `p = ${fmt(sigmoid(final))}`));
  card("puntuacion", "3", `Por qué ${CATEGORIES[k]} tiene esta puntuación`,
    "Descomposición exacta. Se parte de la puntuación de un informe típico y cada fragmento suma (rojo) o resta (azul). Si la barra final cruza el umbral, el modelo esperaría una recomendación de este tipo. Unidades: log-odds, la escala en la que el modelo suma.",
    catPicker(), el("div", { style: "overflow-x:auto" }, svg));
}

// ---------- 4. ¿Y si…? ----------
function drawWhatIf() {
  const R = S.rep, k = S.cat, n = R.chunks.length, contrib = R.contrib, b = R.b;
  const p0 = R.proba[k], positive = p0 >= 0.5;
  const order = [...Array(n).keys()].sort((i, j) => positive ? contrib[j][k] - contrib[i][k] : contrib[i][k] - contrib[j][k]);
  const maxR = Math.max(1, Math.min(n - 1, 40));
  const curve = [p0], rem = new Set();
  for (let t = 0; t < maxR; t++) { rem.add(order[t]); curve.push(probaWithout(contrib, b, rem)[k]); }
  const flip = curve.findIndex((p) => (p >= 0.5) !== positive);
  const W = Math.max(420, Math.min(560, $("#app").clientWidth / 2 - 50)), H = 220, l = 40, r = 16, t = 12, bt = 34;
  const X = (i) => l + (i / maxR) * (W - l - r), Y = (p) => t + (1 - p) * (H - t - bt);
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": "Probabilidad al quitar los fragmentos más influyentes" });
  [0, 0.25, 0.5, 0.75, 1].forEach((g) => svg.append(sv("line", { x1: l, x2: W - r, y1: Y(g), y2: Y(g), stroke: "var(--line)", class: g === 0.5 ? "thr" : "" }), sv("text", { x: l - 6, y: Y(g) + 4, "text-anchor": "end" }, fmt(g, g === 0.5 ? 1 : 2))));
  svg.append(sv("polyline", { points: curve.map((p, i) => `${X(i)},${Y(p)}`).join(" "), fill: "none", stroke: "var(--accent)", "stroke-width": 2, "stroke-linejoin": "round" }));
  if (flip > 0) svg.append(sv("circle", { cx: X(flip), cy: Y(curve[flip]), r: 5, fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": 2 }),
    sv("text", { x: Math.min(X(flip) + 8, W - 90), y: Y(curve[flip]) + (positive ? 16 : -9), class: "lbl-strong" }, `cambia con ${flip}`));
  svg.append(sv("text", { x: l, y: H - 8 }, "0"), sv("text", { x: W - r, y: H - 8, "text-anchor": "end" }, `${maxR} fragmentos quitados`));
  const hair = sv("line", { y1: t, y2: H - bt, stroke: "var(--ink-3)", opacity: 0 });
  const dot = sv("circle", { r: 4, fill: "var(--accent)", opacity: 0 });
  svg.append(hair, dot);
  const hit = sv("rect", { x: l, y: t, width: W - l - r, height: H - t - bt, class: "hit" });
  hit.addEventListener("pointermove", (ev) => {
    const bx = svg.getBoundingClientRect(); const i = Math.max(0, Math.min(maxR, Math.round(((ev.clientX - bx.left - l) / (W - l - r)) * maxR)));
    hair.setAttribute("x1", X(i)); hair.setAttribute("x2", X(i)); hair.setAttribute("opacity", 1);
    dot.setAttribute("cx", X(i)); dot.setAttribute("cy", Y(curve[i])); dot.setAttribute("opacity", 1);
    tip(ev, `p = ${fmt(curve[i])}`, i ? `Quitando los ${i} fragmentos que más ${positive ? "la respaldan" : "la frenan"}` : "Informe completo", i ? `El último quitado: ${fragLabel(R, order[i - 1])}` : "");
  });
  hit.addEventListener("pointerleave", () => { hair.setAttribute("opacity", 0); dot.setAttribute("opacity", 0); untip(); });
  svg.append(hit);

  const secs = R.sections ? [...new Set(R.sections)] : [];
  const out = el("div");
  const seg = el("div", { class: "seg", role: "group", "aria-label": "Leer solo una sección" });
  const showOnly = (sec) => {
    seg.querySelectorAll("button").forEach((x) => x.classList.toggle("active", x.dataset.s === sec));
    const removed = new Set(R.sections.map((s, i) => (s === sec ? -1 : i)).filter((i) => i >= 0));
    out.replaceChildren(dumbbell(R.proba, probaWithout(contrib, b, removed), `solo «${sec}»`));
  };
  secs.forEach((s) => seg.append(el("button", { "data-s": s, onclick: () => showOnly(s) }, `Solo ${s}`)));
  card("ysi", "4", "¿Y si…?",
    "Contrafactuales exactos: se recalcula la media sin los fragmentos quitados. Si la decisión cambia quitando muy pocos, depende de poco texto y esos pasajes merecen una lectura atenta.",
    catPicker(),
    el("div", { class: "grid2" },
      el("div", {}, el("h3", {}, positive ? `¿Cuánto texto sostiene ${CATEGORIES[k]}?` : `¿Cuánto texto frena ${CATEGORIES[k]}?`),
        el("p", { class: "fine" }, flip > 0 ? `Quitando los ${flip} fragmentos que más ${positive ? "la respaldan" : "la frenan"} (${pct(flip / n)} del informe), ${positive ? "deja de respaldarse" : "pasaría a respaldarse"}.`
          : `Quitando hasta ${maxR} fragmentos no cambia: ${positive ? "el respaldo está muy repartido" : "nada en el texto la respalda con fuerza"}.`),
        svg),
      el("div", {}, el("h3", {}, "¿Y si el modelo leyera solo una parte del informe?"),
        secs.length ? seg : el("p", { class: "fine" }, "No se pudieron identificar las secciones de este informe."),
        out,
        el("p", { class: "fine" }, "También puedes quitar fragmentos concretos desde «Texto completo»; las gráficas se recalculan."))));
  if (secs.length) showOnly(secs.includes("análisis") ? "análisis" : secs[0]);
}
function dumbbell(P0, P1, label) {
  const W = 440, l = 176, r = 16, rowH = 22, H = rowH * 7 + 22;
  const X = (p) => l + p * (W - l - r);
  const svg = sv("svg", { width: W, height: H, role: "img", "aria-label": `Probabilidades con el informe completo y ${label}` });
  svg.append(sv("line", { x1: X(0.5), x2: X(0.5), y1: 0, y2: H - 18, class: "thr" }));
  CATEGORIES.forEach((c, k) => {
    const y = k * rowH + 12;
    const info = () => [`${fmt(P0[k])} → ${fmt(P1[k])}`, `${c} · ${nameOf(c)}`, `Informe completo → ${label}`];
    svg.append(sv("text", { x: 0, y: y + 4 }, `${c} ${nameOf(c)}`), sv("line", { x1: X(P0[k]), x2: X(P1[k]), y1: y, y2: y, stroke: "var(--ink-3)", "stroke-width": 2 }),
      sv("circle", { cx: X(P0[k]), cy: y, r: 4, fill: "var(--surface)", stroke: "var(--ink-2)", "stroke-width": 2 }),
      sv("circle", { cx: X(P1[k]), cy: y, r: 5, fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": 2 }),
      sv("rect", { x: 0, y: y - 10, width: W, height: 20, class: "hit", onpointermove: (ev) => tip(ev, ...info()), onpointerleave: untip }));
  });
  svg.append(sv("text", { x: X(0), y: H - 2 }, "0"), sv("text", { x: X(0.5), y: H - 2, "text-anchor": "middle" }, "0,5"), sv("text", { x: X(1), y: H - 2, "text-anchor": "end" }, "1"));
  return el("div", {}, svg, el("div", { class: "legend" }, el("span", {}, "○ informe completo"), el("span", {}, el("span", { class: "sw", style: "background:var(--accent);border-radius:50%" }), label)));
}

// ---------- 5. Palabras ----------
function drawWords() {
  const R = S.rep, c = CATEGORIES[S.cat], k = S.cat;
  const ig = R.ig?.[c];
  const chunkIdx = S.frag ?? ig?.chunk ?? argmax(R.contrib.map((r) => r[k]));
  const hasIG = ig && ig.chunk === chunkIdx;
  const methods = hasIG ? [["ig", "Integrated Gradients"], ...(ig.shap ? [["shap", "SHAP"], ["lime", "LIME"]] : [])] : [];
  const method = methods.some(([m]) => m === S.method) ? S.method : "ig";
  let body;
  if (!hasIG) {
    const avail = Object.entries(R.ig || {});
    body = [el("p", { class: "fine" }, R.kind === "upload"
      ? "La atribución por palabra necesita el transformer con gradientes y no se calcula en el navegador. Para tu informe tienes el nivel de fragmento, que además es el más fiable."
      : `La atribución por palabra está precalculada en el fragmento que más respalda cada categoría predicha o emitida${avail.length ? ": " : "."}`,
      avail.map(([x, v], q) => [q ? ", " : "", el("button", { class: "linkbtn", onclick: () => { S.cat = CATEGORIES.indexOf(x); S.frag = v.chunk; drawAll(); $("#palabras").scrollIntoView({ behavior: "smooth" }); } }, `${x} (fragmento ${v.chunk + 1})`)])),
    el("div", { class: "words" }, R.chunks[chunkIdx].w.join(" "))];
  } else {
    const vals = ig[method];
    const mx = Math.max(...vals.map(Math.abs)) || 1;
    const words = R.chunks[chunkIdx].w, marked = new Set(R.chunks[chunkIdx].m);
    const text = el("div", { class: "words" }, words.map((w, i) => {
      const s = el("span", { class: `w${marked.has(i) ? " orig" : ""}`, style: `background:${div(vals[i] / mx)}` }, w);
      hover(s, () => [`${vals[i] >= 0 ? "+" : ""}${fmt(vals[i], 4)}`, `«${w}» → ${c}`, marked.has(i) ? "Nombre o identificador: el modelo leyó NOMBRE o NUM en su lugar." : ""]);
      return [s, " "];
    }));
    const agg = new Map();
    words.forEach((w, i) => { const key = marked.has(i) ? "[nombre o número]" : w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, ""); if (key.length > 1) agg.set(key, (agg.get(key) || 0) + vals[i]); });
    const ranked = [...agg].sort((a, b) => b[1] - a[1]);
    const list = [...ranked.slice(0, 8).filter(([, v]) => v > 0), ...ranked.slice(-5).reverse().filter(([, v]) => v < 0)];
    const mxr = Math.max(...list.map(([, v]) => Math.abs(v))) || 1;
    const BW = 330, mid = 165, lh = 20;
    const bars = sv("svg", { width: BW, height: list.length * lh + 8, role: "img", "aria-label": "Palabras con más atribución" });
    bars.append(sv("line", { x1: mid, x2: mid, y1: 0, y2: list.length * lh + 6, stroke: "var(--line)" }));
    list.forEach(([w, v], j) => {
      const len = (Math.abs(v) / mxr) * (mid - 80);
      const y = j * lh + 4;
      bars.append(sv("rect", { x: v >= 0 ? mid : mid - len, y, width: Math.max(2, len), height: 13, rx: 3, fill: v >= 0 ? "var(--pos)" : "var(--neg)" }),
        sv("text", { x: v >= 0 ? mid - 6 : mid + 6, y: y + 10.5, "text-anchor": v >= 0 ? "end" : "start" }, w.length > 20 ? w.slice(0, 19) + "…" : w),
        sv("rect", { x: 0, y: y - 3, width: BW, height: lh, class: "hit", onpointermove: (ev) => tip(ev, `${v >= 0 ? "+" : ""}${fmt(v, 4)}`, `«${w}»`, `${methods.find(([m]) => m === method)[1]}, sumando sus apariciones en el fragmento`), onpointerleave: untip }));
    });
    const ag = ig.agree;
    body = [
      methods.length > 1 ? el("div", { class: "seg", role: "group", "aria-label": "Método" }, methods.map(([m, t]) => el("button", { class: m === method ? "active" : "", onclick: () => { S.method = m; drawWords(); } }, t))) : null,
      ag ? el("div", { class: "agree" }, el("span", {}, `Acuerdo entre métodos (correlación de Spearman): IG–SHAP ${fmt(ag.ig_shap?.spearman)} · IG–LIME ${fmt(ag.ig_lime?.spearman)} · SHAP–LIME ${fmt(ag.shap_lime?.spearman)}`),
        el("span", { class: "fine" }, "Si el acuerdo es bajo, las palabras concretas deben leerse con cautela.")) : null,
      el("div", { class: "grid2", style: "grid-template-columns: minmax(0,2fr) minmax(0,1fr)" }, text,
        el("div", {}, el("h3", { style: "margin-top:0" }, "Palabras que más pesan"), bars,
          el("p", { class: "fine" }, "Rojo: empuja hacia la categoría; azul: la frena. Subrayado con puntos: nombres o identificadores que el modelo leyó anonimizados.")))];
  }
  card("palabras", "5", `Qué palabras pesan (${c} · ${nameOf(c)})`,
    `${fragLabel(R, chunkIdx)}. Integrated Gradients reparte la puntuación del fragmento entre sus palabras. Es un nivel orientativo: en las pruebas del proyecto, IG y SHAP coinciden solo moderadamente, y la evidencia fiable es la del fragmento entero.`,
    catPicker(), ...body);
}

// ---------- 6. Recomendaciones emitidas ----------
function recsOf(R) {
  const seen = new Set(), recs = [], reasons = [];
  for (const x of R.recs || []) {
    const key = x.texto.toLowerCase().replace(/[^\p{L}]/gu, "").slice(0, 80);
    if (seen.has(key) || isEnglish(x.texto)) continue;   // el apéndice en inglés repite las recomendaciones
    seen.add(key);
    (NO_REC.test(x.texto) ? reasons : recs).push(x);
  }
  return { recs, reasons };
}
function drawRecs() {
  const R = S.rep, A = R.auditoria || { motivos: [] };
  const { recs } = recsOf(R);
  const why = A.motivos || [];
  if (!recs.length && !why.length) { $("#recs").replaceChildren(); return; }
  card("recs", "6", recs.length ? "Recomendaciones emitidas y dónde se discute su tema" : "Por qué no se emitieron recomendaciones",
    recs.length ? "Texto de las recomendaciones del informe (sección «Recomendaciones» del PDF). Para cada una, el pasaje del informe más parecido en contenido: dónde se trata el problema que la recomendación quiere resolver. Es una búsqueda por similitud, no una explicación del modelo."
      : "El modelo no lee la sección de recomendaciones (es lo que tiene que adivinar). La auditoría sí la lee para saber por qué no se recomendó nada.",
    recs.map((x, j) => el("div", { class: "rec" },
      el("div", {}, x.cat ? el("span", { class: "chip on", title: nameOf(x.cat) }, x.cat) : el("span", { class: "fine" }, `nº ${j + 1}`)),
      el("div", {}, el("div", {}, x.texto),
        el("div", { class: "ev" }, "Pasaje más relacionado: ", x.evidencia.map(([i, sim], q) => [q ? " · " : "", el("button", { class: "linkbtn", onclick: () => openFrag(i) }, fragLabel(R, i)), ` (similitud ${fmt(sim)})`]))))),
    why.length ? el("div", { style: recs.length ? "margin-top:14px" : "" }, recs.length ? el("h3", {}, "Lo que el informe dice sobre no recomendar") : null,
      why.map((m) => el("div", { class: "rec" }, el("div", {}, el("span", { class: `st st-${m.tipo === "sin_motivo" ? "gap" : "justified"}` }, el("i", { "aria-hidden": "true" }, m.tipo === "sin_motivo" ? "△" : "◇"))),
        el("div", {}, el("b", {}, m.etiqueta), el("div", {}, `«${m.texto}»`), m.cats.length ? el("div", { class: "ev" }, `Temas: ${m.cats.map((c) => `${c} ${nameOf(c)}`).join(", ")}`) : null))),
      el("p", { class: "fine" }, "Los motivos se detectan con reglas explícitas sobre el texto («no se establecen recomendaciones, dado que…»). Un motivo convierte un posible hueco en «hueco justificado», pero sigue siendo auditable: ¿se ejecutó la medida prevista?")) : null,
    recs.some((x) => !x.cat) ? el("p", { class: "fine" }, "Cuando el número de recomendaciones del PDF no coincide con el de la base de datos europea no se puede asignar la categoría de cada una por separado; las categorías del informe están en el resumen.") : null);
}

// ---------- 7. Informes parecidos ----------
function drawSimilar() {
  const R = S.rep, c = CATEGORIES[S.cat];
  const list = R.similar || [];
  const step = R.recs?.length || R.auditoria?.motivos?.length ? "7" : "6";
  if (!list.length) { card("parecidos", step, "Informes parecidos", "No disponible."); return; }
  const have = list.filter((x) => x.labels.includes(c)).length;
  card("parecidos", step, "Informes parecidos",
    "Los informes del archivo cuyo texto más se parece a este, según la representación del modelo. Sirven para comparar: ¿recibieron casos parecidos las mismas recomendaciones? Con borde azul, las categorías que comparten con este informe.",
    el("p", {}, el("b", {}, `${have} de ${list.length}`), ` informes parecidos recibieron ${c} (${nameOf(c).toLowerCase()})${R.kind === "upload" ? "." : `; este informe ${R.labels.includes(c) ? "también" : "no"}.`}`),
    list.map((x) => {
      const [kind, date, ...place] = x.title.split(" · ");
      return el("a", { class: "sim", href: `#/informe/${x.id}` },
        el("div", { class: "tt" }, el("small", {}, x.id), `${kind} · ${date || x.year}`, el("div", { class: "muted", style: "font-size:.84rem" }, place.join(" · ")),
          el("div", { class: "chips", style: "margin-top:4px" }, x.labels.length ? x.labels.map((l) => el("span", { class: `chip on${R.labels.includes(l) ? " match" : ""}`, title: nameOf(l) }, l)) : el("span", { class: "fine" }, "sin recomendaciones"))),
        hover(el("div", {}, el("div", { class: "num", style: "text-align:right;font-size:.86rem" }, `similitud ${fmt(x.sim)}`), el("div", { class: "simbar" }, el("span", { style: `width:${Math.max(0, x.sim) * 100}%` }))),
          () => [fmt(x.sim), "Similitud del coseno", "Medida respecto al informe medio del archivo: 0 = nada en común más allá de lo típico; 1 = idéntico."]));
    }));
}

// ---------- 8. Texto completo ----------
function drawText() {
  const R = S.rep, k = S.cat, n = R.chunks.length, c = CATEGORIES[k];
  const col = R.contrib.map((r) => r[k]), mx = Math.max(...col.map(Math.abs)) || 1;
  const ig = R.ig?.[c];
  card("texto", "", "Texto completo",
    `Los ${n} fragmentos tal y como los leyó el modelo, con los nombres reales para que se lea mejor. El color del borde indica cuánto empuja cada uno hacia ${c} (${nameOf(c).toLowerCase()}). Puedes quitar fragmentos para ver cómo cambia el análisis.`,
    catPicker(),
    R.chunks.map((ch, i) => {
      const open = S.frag === i;
      return el("div", { id: `frag-${i}`, class: `frag${open ? " sel" : " collapsed"}`, style: `border-left-color:${div(col[i] / mx)};${S.removed.has(i) ? "opacity:.45" : ""}` },
        el("div", { class: "fh", onclick: () => { S.frag = open ? null : i; drawText(); if (!open) drawWords(); } },
          el("b", {}, `Fragmento ${i + 1}`), el("span", { class: "sec-tag" }, R.sections?.[i] || ""), el("span", { class: "v" }, `${col[i] >= 0 ? "+" : ""}${fmt(col[i], 3)} → ${c}`),
          ig?.chunk === i ? el("span", { class: "badge" }, "con atribución por palabra") : null,
          isEnglish(ch.w.join(" ")) ? el("span", { class: "badge warn", title: "Desde 2020, el Reglamento (UE) 2020/572 exige un resumen en inglés; quedó dentro del texto que lee el modelo." }, "apéndice obligatorio en inglés") : null,
          el("button", { class: "btn ghost", style: "margin-left:auto;padding:2px 8px;font-size:.76rem", onclick: (e) => { e.stopPropagation(); S.removed.has(i) ? S.removed.delete(i) : S.removed.add(i); recompute(); } }, S.removed.has(i) ? "devolver" : "quitar")),
        el("div", { class: "ft" }, ch.w.join(" ")));
    }));
}

// =====================================================================================================
// ANALIZAR UN INFORME PROPIO
// =====================================================================================================
const U = {};
function renderUpload() {
  const paste = el("textarea", { placeholder: "Pega aquí el texto del informe (hechos, análisis y causas)…", "aria-label": "Texto del informe" });
  const status = el("div", { class: "fine" });
  const notes = el("div", { class: "notes", hidden: true });
  const bar = el("div", { class: "progress", hidden: true }, el("span"));
  const file = el("input", { type: "file", accept: ".pdf,.txt", hidden: true, onchange: (e) => handleFile(e.target.files[0]) });
  const drop = el("div", { class: "drop", tabindex: 0, role: "button", onclick: () => file.click(), onkeydown: (e) => { if (e.key === "Enter") file.click(); } },
    el("div", { style: "font-size:1.6rem;color:var(--accent)" }, "⇪"), el("b", {}, "Sube un PDF o un .txt"), el("span", { class: "fine" }, "o arrástralo aquí. El texto no sale de tu navegador."), file);
  ["dragover", "dragenter"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  const go = el("button", { class: "btn", onclick: () => analyzeUpload(paste.value, status, notes, bar, go) }, "Analizar");

  async function handleFile(f) {
    if (!f) return;
    status.replaceChildren(el("span", { class: "spinner" }), "Leyendo…");
    try {
      paste.value = f.name.toLowerCase().endsWith(".txt") ? await f.text() : await readPdf(f, status);
      status.textContent = `${f.name}: texto extraído. Revísalo si quieres y pulsa «Analizar».`;
    } catch (e) { status.textContent = `No se pudo leer el archivo: ${e.message}`; }
  }
  $("#app").replaceChildren(
    el("h1", {}, "Analizar un informe propio"),
    el("p", { class: "lead" }, "Sube un informe de investigación ferroviaria en español. Se quita la sección de recomendaciones (es lo que el modelo tiene que adivinar), se anonimizan los nombres propios igual que en el entrenamiento y se analiza en tu navegador con el modelo entrenado con los 298 informes del archivo. La primera vez descarga el transformer, unos 560 MB."),
    el("div", { class: "upload" }, drop, paste),
    el("div", { style: "display:flex;gap:12px;align-items:center;margin-top:12px;flex-wrap:wrap" }, go, status), bar, notes);
}

async function readPdf(f, status) {
  if (!window.pdfjsLib) {
    await new Promise((res, rej) => { const s = document.createElement("script"); s.src = PDFJS + "pdf.min.js"; s.onload = res; s.onerror = rej; document.head.append(s); });
    window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS + "pdf.worker.min.js";
  }
  const pdf = await window.pdfjsLib.getDocument({ data: await f.arrayBuffer() }).promise;
  let out = "";
  for (let p = 1; p <= pdf.numPages; p++) {
    status.textContent = `Leyendo página ${p} de ${pdf.numPages}…`;
    const content = await (await pdf.getPage(p)).getTextContent();
    out += content.items.map((it) => it.str + (it.hasEOL ? "\n" : " ")).join("") + "\n";
  }
  return out;
}

async function analyzeUpload(raw, status, notes, bar, btn) {
  if (raw.trim().split(/\s+/).length < 50) { status.textContent = "Hace falta un texto más largo (al menos 50 palabras)."; return; }
  const { text, notes: ns } = cleanReport(raw);
  notes.hidden = false;
  notes.replaceChildren(...ns.map((x) => el("p", {}, x)), el("p", {}, `Texto que entra al modelo: ${text.split(/\s+/).length.toLocaleString("es")} palabras.`));
  btn.disabled = true; bar.hidden = false;
  try {
    status.replaceChildren(el("span", { class: "spinner" }), "Cargando el modelo…");
    if (!U.model) {
      const [lexicon, emb, simv, index] = await Promise.all([json("data/lexicon.json"), bin("data/model_emb_full.bin"), bin("data/similitud.bin"), loadIndex()]);
      U.anonymize = makeAnonymizer(lexicon); U.model = makeEmbModel(emb);
      U.mean = simv.subarray(0, DIM); U.V = simv.subarray(DIM); U.index = index;
    }
    if (!U.extractor) {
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
      const tryDevice = (device) => pipeline("feature-extraction", ENCODER, { dtype: "fp16", device, progress_callback });
      try { U.extractor = navigator.gpu ? await tryDevice("webgpu") : await tryDevice("wasm"); } catch { U.extractor = await tryDevice("wasm"); }
    }
    const chunks = chunkText(U.anonymize(text));
    const embs = [];
    for (let i = 0; i < chunks.length; i += 4) {
      status.textContent = `Codificando fragmentos: ${i} de ${chunks.length}`;
      bar.firstElementChild.style.width = `${(i / chunks.length) * 100}%`;
      const out = await U.extractor(chunks.slice(i, i + 4).map((t) => "passage: " + t), { pooling: "mean", normalize: true });
      embs.push(...out.tolist());
    }
    const contrib = U.model.contributions(embs);
    const proba = probaWithout(contrib, U.model.b);
    // informes parecidos: media de fragmentos centrada en el informe medio del archivo (como en Python)
    const m = new Float32Array(DIM);
    embs.forEach((e) => { for (let j = 0; j < DIM; j++) m[j] += e[j] / embs.length; });
    for (let j = 0; j < DIM; j++) m[j] -= U.mean[j];
    const norm = Math.hypot(...m) || 1;
    const sims = U.index.map((x, r) => { let s = 0; for (let j = 0; j < DIM; j++) s += m[j] * U.V[r * DIM + j]; return [s / norm, x]; }).sort((a, b) => b[0] - a[0]).slice(0, 6);
    S.rep = {
      kind: "upload", id: null, title: `Informe propio · ${new Date().toLocaleDateString("es")} · ${text.split(/\s+/).slice(0, 8).join(" ")}…`,
      labels: [], proba, b: Array.from(U.model.b), contrib, sections: null, ig: {}, recs: [], llm: null, reiteraciones: [],
      chunks: chunks.map((c) => ({ w: c.split(/\s+/), m: [] })),
      similar: sims.map(([s, x]) => ({ id: x.id, year: x.year, title: x.title, labels: x.labels, sim: s })),
    };
    S.cat = argmax(proba); S.frag = null; S.removed = new Set();
    status.textContent = ""; bar.hidden = true;
    location.hash = "#/analizar/resultado";
  } catch (e) {
    status.textContent = `Error: ${e.message}. Prueba con Chrome o Edge recientes, o con un texto más corto.`;
  } finally { btn.disabled = false; }
}

// ---------- tema y tamaño ----------
$("#theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
});
let rz;
window.addEventListener("resize", () => {
  clearTimeout(rz);
  rz = setTimeout(() => { if (S.rep && /informe\/|resultado/.test(location.hash)) { drawEvidence(); drawScore(); drawWhatIf(); } }, 200);
});

route();
