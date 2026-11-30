"""XAI global del modelo de embeddings: Integrated Gradients agregados sobre muchos fragmentos (sección 6.1).

Pregunta: ¿miran el baseline TF-IDF y el modelo de embeddings las mismas palabras?

1. Para cada categoría k se eligen los K fragmentos con mayor contribución a k (W_k · e) entre los informes
   de entrenamiento (train + validación, sin Angrois) que tienen la categoría.
2. IG por token sobre cada fragmento; las subpalabras se unen en palabras (el tokenizador de XLM-R marca el
   inicio de palabra con "▁") y se normalizan (minúsculas, sin tildes ni puntuación).
3. Importancia global de una palabra para k = suma de su IG en los K fragmentos (palabras en >= 3 fragmentos;
   se excluyen palabras vacías del ranking).
4. Comparación con el TF-IDF: solapamiento del top-20 (unigramas) y fracción de posibles atajos
   (mismos patrones que text_global.py) en cada top-20.

5. Medida de memorización: una "palabra de caso" es la que aparece en MAX_DF_CASE informes de entrenamiento
   o menos (nombres de estaciones, trenes o empresas de un suceso concreto). Se cuenta qué fracción del top-10
   de cada categoría son palabras de caso: cuanto más alta, más aprende el modelo qué accidentes tenían una
   categoría en vez de qué hallazgos llevan a ella.

Uso:
    python -m src.xai.text_global_ig                 # modelo principal (~15 min en CPU)
    python -m src.xai.text_global_ig --anonimizado   # modelo con nombres anonimizados (src.text.train_anonymized)

Salidas: reports/text_embeddings_top_words.csv (top-50 sin palabras vacías), reports/text_embeddings_words_all.csv,
         reports/text_global_comparison.csv, reports/text_global_memorization.csv
         (con --anonimizado, los mismos nombres con el sufijo _anon, salvo la comparación con TF-IDF)
"""

import argparse

import re
import unicodedata

import numpy as np
import pandas as pd

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS, SPLITS
from src.xai.text_global import shortcut_type
from src.xai.text_local import TextExplainer

K_CHUNKS = 15
IG_STEPS = 100
MIN_CHUNKS = 3
TOP = 20
TOP_CASE = 10
MAX_DF_CASE = 5
# palabras vacías del español (y restos del prefijo): suman mucha IG solo por frecuencia
STOPWORDS = set("""de la el en y a los las del se que por con un una para al su sus lo como es son fue ha
han no o e u le les mas pero este esta estos estas ese esa entre sobre sin desde hasta cuando donde ya muy
tambien segun dicho dicha dichos dichas otro otra otros otras ser estar haber tiene tienen cual cuales
passage""".split())


def normalize(word: str) -> str:
    word = unicodedata.normalize("NFKD", word.lower())
    word = "".join(ch for ch in word if not unicodedata.combining(ch))
    return re.sub(r"[^\w]", "", word)


def word_attributions(ig: pd.DataFrame, special: set[str], n_prefix: int) -> dict[str, float]:
    """Suma la IG de las subpalabras de cada palabra; devuelve {palabra: IG total en el fragmento}."""
    toks = ig[~ig["token"].isin(special)].iloc[n_prefix:]
    words, current, score = {}, "", 0.0
    for tok, val in zip(toks["token"], toks["ig"]):
        if tok.startswith("▁") and current:
            w = normalize(current)
            if w:
                words[w] = words.get(w, 0.0) + score
            current, score = "", 0.0
        current += tok.lstrip("▁")
        score += val
    w = normalize(current)
    if w:
        words[w] = words.get(w, 0.0) + score
    return words


def document_frequency(texts) -> dict[str, int]:
    df: dict[str, int] = {}
    for t in texts:
        for w in {normalize(x) for x in t.split()}:
            df[w] = df.get(w, 0) + 1
    return df


def memorization(top_words: pd.DataFrame, df: dict[str, int], label: str) -> pd.DataFrame:
    rows = []
    for cat, g in top_words.groupby("categoria"):
        top = g.head(TOP_CASE)
        case = [w for w in top["palabra"] if df.get(w, 0) <= MAX_DF_CASE]
        rows.append({"modelo": label, "categoria": cat, f"palabras_de_caso_top{TOP_CASE}": len(case),
                     "palabras_de_caso": ", ".join(case), "top": ", ".join(top["palabra"])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anonimizado", action="store_true")
    args = parser.parse_args()
    suffix = "_anon" if args.anonimizado else ""
    ex = TextExplainer("models/text_embeddings_anon.joblib" if args.anonimizado else "models/text_embeddings.joblib")
    special = set(ex.tokenizer.all_special_tokens)
    n_prefix = len(ex.tokenizer("passage:", add_special_tokens=False)["input_ids"])
    eligible = (ex.data["occurrence_id"] != ANGROIS) & (ex.data["year"] <= SPLITS["val"][1])

    rows = []
    for k, cat in enumerate(CATEGORIES):
        docs = np.flatnonzero(eligible & (ex.data[cat] == 1))
        chunk_ids = np.flatnonzero(np.isin(ex.doc_index, docs))
        contrib = ex.emb[chunk_ids] @ ex.W[k]
        chosen = chunk_ids[np.argsort(-contrib)[:K_CHUNKS]]
        totals, counts = {}, {}
        for c in chosen:
            for w, v in word_attributions(ex.integrated_gradients(str(ex.chunks[c]), cat, n_steps=IG_STEPS),
                                          special, n_prefix).items():
                totals[w] = totals.get(w, 0.0) + v
                counts[w] = counts.get(w, 0) + 1
        s = pd.DataFrame({"palabra": list(totals), "ig_total": list(totals.values()),
                          "n_fragmentos": [counts[w] for w in totals]})
        s = s[(s["n_fragmentos"] >= MIN_CHUNKS) & (s["palabra"].str.len() > 1)].sort_values("ig_total", ascending=False)
        s["vacia"] = s["palabra"].isin(STOPWORDS)
        s.insert(0, "categoria", cat)
        rows.append(s)
        print(f"{cat}: " + ", ".join(s.loc[~s["vacia"], "palabra"].head(15)))
    top_words = pd.concat(rows)
    top_words.to_csv(f"reports/text_embeddings_words_all{suffix}.csv", index=False)  # todas, para reordenar sin recalcular
    top_words = top_words[~top_words["vacia"]].groupby("categoria").head(50)
    top_words["atajo"] = top_words["palabra"].map(shortcut_type)
    top_words.to_csv(f"reports/text_embeddings_top_words{suffix}.csv", index=False)

    df = document_frequency(ex.data.loc[eligible, "text"])
    mem = memorization(top_words, df, "anonimizado" if args.anonimizado else "principal")
    mem.to_csv(f"reports/text_global_memorization{suffix}.csv", index=False)
    print(mem.drop(columns="top").to_string(index=False))
    if args.anonimizado:
        return

    tfidf = pd.read_csv("reports/text_baseline_top_terms.csv")
    comp = []
    for cat in CATEGORIES:
        emb_top = top_words[top_words["categoria"] == cat].head(TOP)
        tf = tfidf[(tfidf["categoria"] == cat) & ~tfidf["termino"].str.contains(" ")]  # unigramas
        tf_top = set(tf["termino"].head(TOP).map(normalize))
        comp.append({"categoria": cat, "top20_comun": len(set(emb_top["palabra"]) & tf_top),
                     "comunes": ", ".join(sorted(set(emb_top["palabra"]) & tf_top)),
                     "atajos_embeddings": int((emb_top["atajo"] != "").sum()),
                     "atajos_tfidf": int(tfidf[(tfidf["categoria"] == cat)]["atajo"].notna().sum())})
    comp = pd.DataFrame(comp)
    comp.to_csv("reports/text_global_comparison.csv", index=False)
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
