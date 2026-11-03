// Motor de los dos modelos de texto en el navegador (mismos cálculos que el código Python del repositorio).
// - TF-IDF + regresión logística: reproduce TfidfVectorizer(lowercase, strip_accents="unicode", ngram (1,2),
//   sublinear_tf) de scikit-learn y la regresión one-vs-rest.
// - Embeddings: fragmentos de 200 palabras, multilingual-e5-base (prefijo "passage: ", media + normalización),
//   media de fragmentos y regresión logística ya combinada con el StandardScaler: logit = b + W · media.
//   La contribución del fragmento i a la categoría k es W_k · (e_i - ē) / n, con ē el fragmento medio del
//   entrenamiento (aditiva y exacta; b ya incluye W · ē).

export const CATEGORIES = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"];
export const CHUNK_WORDS = 200;
export const DIM = 768;
export const sigmoid = (z) => 1 / (1 + Math.exp(-z));
export const logit = (p) => Math.log(p / (1 - p));

// ---------- TF-IDF ----------
export function tokenize(text) {
  // sklearn: minúsculas, NFKD sin marcas diacríticas, token_pattern (?u)\b\w\w+\b
  const t = text.toLowerCase().normalize("NFKD").replace(/\p{M}/gu, "");
  return t.match(/[\p{L}\p{N}_]{2,}/gu) || [];
}

export function makeTfidf(vocab, floats) {
  const V = vocab.length, K = CATEGORIES.length;
  const index = new Map(vocab.map((w, i) => [w, i]));
  const idf = floats.subarray(0, V);
  const coef = CATEGORIES.map((_, k) => floats.subarray(V + k * V, V + (k + 1) * V));
  const intercept = floats.subarray(V + K * V, V + K * V + K);

  function vectorize(text) {
    const tokens = tokenize(text);
    const counts = new Map();
    const add = (term) => {
      const j = index.get(term);
      if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
    };
    tokens.forEach(add);
    for (let i = 0; i + 1 < tokens.length; i++) add(tokens[i] + " " + tokens[i + 1]);
    let norm = 0;
    const x = new Map();
    for (const [j, c] of counts) {
      const v = (1 + Math.log(c)) * idf[j];
      x.set(j, v);
      norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [j, v] of x) x.set(j, v / norm);
    return x;
  }

  function explain(text) {
    const x = vectorize(text);
    const logits = CATEGORIES.map((_, k) => {
      let z = intercept[k];
      for (const [j, v] of x) z += v * coef[k][j];
      return z;
    });
    // contribución de cada término presente: x_t · coef_kt (suma exacta del logit menos el intercepto)
    const terms = CATEGORIES.map((_, k) =>
      [...x].map(([j, v]) => ({ term: vocab[j], value: v * coef[k][j] })).sort((a, b) => b.value - a.value));
    return { proba: logits.map(sigmoid), logits, terms, nTerms: x.size };
  }
  return { explain, coef, index };
}

// ---------- Embeddings ----------
export function chunkText(text, size = CHUNK_WORDS) {
  const words = text.trim().split(/\s+/).filter(Boolean);
  const out = [];
  for (let i = 0; i < words.length; i += size) out.push(words.slice(i, i + size).join(" "));
  return out.length ? out : [""];
}

export function makeEmbModel(floats) {
  const K = CATEGORIES.length;
  const W = CATEGORIES.map((_, k) => floats.subarray(k * DIM, (k + 1) * DIM));
  const b = floats.subarray(K * DIM, K * DIM + K); // ya incluye W · ē
  const eBar = floats.subarray(K * DIM + K, K * DIM + K + DIM); // fragmento medio del entrenamiento
  const dot = (w, e) => { let s = 0; for (let j = 0; j < DIM; j++) s += w[j] * (e[j] - eBar[j]); return s; };
  // contrib[i][k] = W_k · (e_i - ē) / n
  const contributions = (embs) => embs.map((e) => W.map((w) => dot(w, e) / embs.length));
  return { W, b, contributions };
}

// Probabilidades a partir de las contribuciones, quitando fragmentos (contrafactual exacto):
// sin el conjunto R, logit_k = b_k + (n / (n - |R|)) · sum_{i no en R} contrib_ik
export function probaWithout(contrib, b, removed = new Set()) {
  const n = contrib.length, m = n - removed.size;
  return CATEGORIES.map((_, k) => {
    if (m === 0) return sigmoid(b[k]);
    let s = 0;
    for (let i = 0; i < n; i++) if (!removed.has(i)) s += contrib[i][k];
    return sigmoid(b[k] + (n / m) * s);
  });
}

// Quita los fragmentos que más empujan la decisión hasta que cambie (umbral 0,5). Devuelve los índices.
export function minimalCounterfactual(contrib, b, k, maxRemove = Infinity) {
  const n = contrib.length;
  const p0 = probaWithout(contrib, b)[k];
  const positive = p0 >= 0.5;
  const order = [...Array(n).keys()].sort((i, j) => positive ? contrib[j][k] - contrib[i][k] : contrib[i][k] - contrib[j][k]);
  const removed = new Set();
  for (const i of order.slice(0, Math.min(maxRemove, n - 1))) {
    removed.add(i);
    const p = probaWithout(contrib, b, removed)[k];
    if ((p >= 0.5) !== positive) return { removed: [...removed], p, flipped: true };
  }
  return { removed: [...removed], p: probaWithout(contrib, b, removed)[k], flipped: false };
}

export function meanNormalized(embs) {
  const m = new Float32Array(DIM);
  for (const e of embs) for (let j = 0; j < DIM; j++) m[j] += e[j] / embs.length;
  const norm = Math.hypot(...m) || 1;
  return m.map((v) => v / norm);
}

// ---------- Texto subido: quitar lo que no entra al modelo ----------
// El modelo se entrenó con resumen + hechos + análisis + causas, nunca con las recomendaciones (son la etiqueta).
export function cleanReport(raw) {
  let text = raw.replace(/\r/g, "");
  const notes = [];
  const lines = text.split("\n");
  const heading = /^\s*(\d+(\.\d+)*\.?\s*)?(propuesta de )?recomendaci[oó]n(es)?( de seguridad| finales)?\s*:?\s*$/i;
  // último encabezado «Recomendaciones» situado en el 60 % final del texto (antes suele estar el índice)
  let cut = -1, pos = 0;
  lines.forEach((l, i) => { if (heading.test(l) && pos > text.length * 0.4) cut = i; pos += l.length + 1; });
  if (cut >= 0) {
    const removedWords = lines.slice(cut).join(" ").split(/\s+/).filter(Boolean).length;
    text = lines.slice(0, cut).join("\n");
    notes.push(`Se ha quitado la sección de recomendaciones (${removedWords.toLocaleString("es")} palabras desde la línea «${lines[cut].trim()}»): es lo que el modelo tiene que adivinar.`);
  } else {
    notes.push("No se ha encontrado un apartado «Recomendaciones» en la segunda mitad del texto. Si tu texto las incluye, quítalas: si no, el modelo las estaría leyendo.");
  }
  const before = text.length;
  text = text.replace(/\[\s*ver\s+recomendaci[oó]n[^\]]*\]/gi, " ");
  if (text.length !== before) notes.push("Se han quitado las referencias «[VER RECOMENDACIÓN …]».");
  return { text: text.replace(/[ \t]+/g, " ").trim(), notes };
}
