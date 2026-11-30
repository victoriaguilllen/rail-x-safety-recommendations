"""XAI local del modelo de embeddings (módulo B).

1. Contribución exacta de cada fragmento. El vector del informe es la media de los embeddings de sus
   n fragmentos, y después vienen un StandardScaler y una regresión logística (lineales). Por tanto:
       logit_k = sum_i  (w_k / s) · e_i / n  +  constante
   La contribución del fragmento i a la categoría k es (w_k / s) · e_i / n: aditiva y exacta.
2. Integrated Gradients por token (Captum) dentro de un fragmento, sobre f_k(fragmento) = (w_k/s)·e(fragmento).
   Línea base: todos los tokens sustituidos por <pad> (salvo los especiales).
3. SHAP por token (masker de texto) sobre la misma función, para contrastar con IG (Spearman entre tokens).
4. Explicación por ejemplos: los 3 informes de entrenamiento más parecidos (coseno) y sus categorías.

Uso como módulo (lo usan el notebook de XAI y el caso Angrois):
    from src.xai.text_local import TextExplainer
    ex = TextExplainer(); ex.chunk_contributions("ES-2566")
"""

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from captum.attr import LayerIntegratedGradients
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import DATA
from src.text.anonymize import anonymize
from src.text.train_anonymized import CACHE as ANON_CACHE
from src.text.train_embeddings import doc_vectors, encode_corpus

DEVICE = "cpu"  # Captum + MPS da problemas con algunas operaciones; para un fragmento basta la CPU


class TextExplainer:
    def __init__(self, model_path: str = "models/text_embeddings.joblib"):
        bundle = joblib.load(model_path)
        pipe = bundle["model"]
        scaler, ovr = pipe.steps[0][1], pipe.steps[1][1]
        self.W = np.vstack([est.coef_[0] for est in ovr.estimators_]) / scaler.scale_  # (k, 768)
        self.b = np.array([est.intercept_[0] for est in ovr.estimators_]) - self.W @ scaler.mean_
        self.pipe = pipe

        self.data = pd.read_parquet(DATA)
        if "lexicon" in bundle:  # modelo anonimizado (src.text.train_anonymized): mismo texto que vio al entrenar
            lexicon = set(bundle["lexicon"])
            self.anonymize = lambda t: anonymize(t, lexicon)
            self.data = self.data.assign(text=self.data["text"].map(self.anonymize))
            self.emb, self.doc_index, self.chunks = encode_corpus(self.data, ANON_CACHE)
        else:
            self.anonymize = lambda t: t
            self.emb, self.doc_index, self.chunks = encode_corpus(self.data)  # lee la caché; no recodifica
        self.chunks = np.array(self.chunks, dtype=object)
        self.doc_vecs = doc_vectors(self.emb, self.doc_index, len(self.data))

        self.encoder = SentenceTransformer(bundle["encoder"], device=DEVICE)
        self.hf = self.encoder[0].auto_model.eval()
        self.tokenizer = self.encoder.tokenizer

    # 1. Contribución por fragmento -------------------------------------------------------------
    def doc_id(self, occurrence_id: str) -> int:
        return int(np.flatnonzero(self.data["occurrence_id"].values == occurrence_id)[0])

    def predict(self, occurrence_id: str) -> pd.Series:
        d = self.doc_id(occurrence_id)
        return pd.Series(self.pipe.predict_proba(self.doc_vecs[[d]])[0], index=CATEGORIES)

    def chunk_contributions(self, occurrence_id: str) -> pd.DataFrame:
        d = self.doc_id(occurrence_id)
        rows = np.flatnonzero(self.doc_index == d)
        contrib = self.emb[rows] @ self.W.T / len(rows)  # (n_fragmentos, k)
        out = pd.DataFrame(contrib, columns=CATEGORIES)
        out.insert(0, "texto", [self.chunks[r] for r in rows])
        return out

    def check_decomposition(self, occurrence_id: str) -> float:
        """Diferencia máxima entre la suma de contribuciones + constante y el logit real (debe ser ~0)."""
        d = self.doc_id(occurrence_id)
        contrib = self.chunk_contributions(occurrence_id)[CATEGORIES].sum().values + self.b
        proba = self.pipe.predict_proba(self.doc_vecs[[d]])[0]
        return float(np.abs(contrib - np.log(proba / (1 - proba))).max())

    # 2. Integrated Gradients por token ---------------------------------------------------------
    def _forward(self, input_ids, attention_mask, k):
        out = self.hf(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return pooled @ torch.tensor(self.W[k], dtype=pooled.dtype)

    def integrated_gradients(self, text: str, category: str, n_steps: int = 50) -> pd.DataFrame:
        k = CATEGORIES.index(category)
        enc = self.tokenizer(f"passage: {text}", return_tensors="pt", truncation=True, max_length=512)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        special = torch.tensor(self.tokenizer.get_special_tokens_mask(ids[0].tolist(), already_has_special_tokens=True)).bool()
        baseline = torch.where(special, ids[0], torch.tensor(self.tokenizer.pad_token_id)).unsqueeze(0)
        lig = LayerIntegratedGradients(lambda i, m: self._forward(i, m, k), self.hf.embeddings)
        attr, delta = lig.attribute(ids, baselines=baseline, additional_forward_args=(mask,), n_steps=n_steps,
                                    return_convergence_delta=True)
        scores = attr.sum(-1)[0].detach().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(ids[0])
        out = pd.DataFrame({"token": tokens, "ig": scores})
        out.attrs["convergence_delta"] = float(delta.abs().item())
        return out

    # 3. SHAP por token -------------------------------------------------------------------------
    def shap_tokens(self, text: str, category: str, max_evals: int = 500) -> pd.DataFrame:
        k = CATEGORIES.index(category)

        def f(texts):
            e = self.encoder.encode([f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=32)
            return e @ self.W[k]

        explainer = shap.Explainer(f, shap.maskers.Text(self.tokenizer))
        sv = explainer([text], max_evals=max_evals, silent=True)
        return pd.DataFrame({"token": sv.data[0], "shap": sv.values[0]})

    def ig_vs_shap(self, text: str, category: str, n_steps: int = 150, max_evals: int = 500) -> dict:
        """Compara IG y SHAP token a token (mismo tokenizador; se alinean por posición).

        IG se calcula sobre "passage: <texto>" y SHAP enmascara solo <texto>: se descartan los tokens
        especiales y los del prefijo (su número se calcula, no se supone) para que las posiciones coincidan.
        """
        ig = self.integrated_gradients(text, category, n_steps=n_steps)
        sh = self.shap_tokens(text, category, max_evals=max_evals)
        n_prefix = len(self.tokenizer("passage:", add_special_tokens=False)["input_ids"])
        ig_vals = ig.loc[~ig["token"].isin(self.tokenizer.all_special_tokens), "ig"].values[n_prefix:]
        sh_vals = sh.loc[sh["token"] != "", "shap"].values
        len_mismatch = abs(len(ig_vals) - len(sh_vals))  # debe ser 0; >0 indica truncado a 512 tokens
        n = min(len(ig_vals), len(sh_vals))
        ig_vals, sh_vals = ig_vals[:n], sh_vals[:n]
        top_ig, top_sh = set(np.argsort(-ig_vals)[:10]), set(np.argsort(-sh_vals)[:10])
        return {"spearman": spearmanr(ig_vals, sh_vals)[0], "top10_overlap": len(top_ig & top_sh),
                "shap_unique": len(np.unique(np.round(sh_vals, 6))),  # pocos valores distintos = SHAP poco resuelto
                "n_tokens": n, "len_mismatch": len_mismatch,
                "ig_delta": ig.attrs["convergence_delta"]}

    # 5. Contrafactual textual: borrar hallazgos (frases) ----------------------------------------
    def sentence_counterfactual(self, occurrence_id: str, category: str, top_chunks: int = 5,
                                max_removed: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
        """¿Qué frases (hallazgos) sostienen la predicción de `category`?

        1. Se dividen en frases los `top_chunks` fragmentos con más contribución a la categoría.
        2. Para cada frase se recodifica su fragmento sin ella y se recalcula la probabilidad del informe
           (el resto de fragmentos no cambia): efecto individual de borrar ese hallazgo.
        3. Borrado acumulativo: se quitan las frases de mayor a menor efecto hasta que la categoría deja de
           predecirse (p < 0,5) o se llega a `max_removed`.
        Devuelve (efecto por frase, curva del borrado acumulativo).
        """
        import re
        k = CATEGORIES.index(category)
        d = self.doc_id(occurrence_id)
        rows = np.flatnonzero(self.doc_index == d)
        E = self.emb[rows].copy()
        logit = lambda M: self.b[k] + M.mean(axis=0) @ self.W[k]
        p0 = float(1 / (1 + np.exp(-logit(E))))
        encode = lambda texts: self.encoder.encode([f"passage: {t}" for t in texts], normalize_embeddings=True,
                                                   batch_size=16)
        order = np.argsort(-(E @ self.W[k]))[:top_chunks]
        sentences = []  # (posición del fragmento en rows, índice de frase, texto)
        for j in order:
            for i, sent in enumerate(re.split(r"(?<=[.;:])\s+", str(self.chunks[rows[j]]))):
                if len(sent.split()) >= 4:
                    sentences.append((j, i, sent))
        variants = []
        for j, i, _ in sentences:
            parts = re.split(r"(?<=[.;:])\s+", str(self.chunks[rows[j]]))
            variants.append(" ".join(p for n, p in enumerate(parts) if n != i))
        new_emb = encode(variants)
        effects = []
        for (j, i, sent), e in zip(sentences, new_emb):
            M = E.copy(); M[j] = e
            effects.append({"fragmento": int(j), "frase": sent, "p_sin_frase": float(1 / (1 + np.exp(-logit(M))))})
        eff = pd.DataFrame(effects)
        eff["delta_p"] = eff["p_sin_frase"] - p0
        eff = eff.sort_values("delta_p").reset_index(drop=True)

        removed, curve, M = {}, [{"frases_quitadas": 0, "p": p0}], E.copy()
        for n, r in enumerate(eff.head(max_removed).itertuples(), 1):
            removed.setdefault(r.fragmento, set()).add(r.frase)
            parts = re.split(r"(?<=[.;:])\s+", str(self.chunks[rows[r.fragmento]]))
            M[r.fragmento] = encode([" ".join(p for p in parts if p not in removed[r.fragmento])])[0]
            p = float(1 / (1 + np.exp(-logit(M))))
            curve.append({"frases_quitadas": n, "p": p, "ultima_frase": r.frase})
            if p < 0.5:
                break
        return eff, pd.DataFrame(curve)

    # 4. Explicación por ejemplos ---------------------------------------------------------------
    def similar_reports(self, occurrence_id: str, k: int = 3, max_year: int | None = None) -> pd.DataFrame:
        d = self.doc_id(occurrence_id)
        v = self.doc_vecs / np.linalg.norm(self.doc_vecs, axis=1, keepdims=True)
        sims = v @ v[d]
        candidates = self.data.assign(similitud=sims)
        candidates = candidates[candidates["occurrence_id"] != occurrence_id]
        if max_year is not None:
            candidates = candidates[candidates["year"] <= max_year]
        top = candidates.nlargest(k, "similitud")
        top["categorias"] = top[CATEGORIES].apply(lambda r: ", ".join(c for c in CATEGORIES if r[c]), axis=1)
        return top[["occurrence_id", "year", "similitud", "categorias"]]
