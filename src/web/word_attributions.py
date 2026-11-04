"""Atribuciones por palabra de un fragmento con tres métodos, alineadas a las mismas palabras (para la web).

La función explicada es la puntuación del fragmento para la categoría k en el modelo de embeddings,
    f_k(fragmento) = W_k · (e(fragmento) - ē)
(e = embedding e5 normalizado, ē = fragmento medio del entrenamiento). Es la misma cantidad que suma el
fragmento al logit del informe, salvo el factor 1/n.

- Integrated Gradients (Captum, vía TextExplainer): gradientes integrados desde una línea base de <pad>.
- SHAP (masker de texto, partition explainer): valores de Shapley aproximados enmascarando tokens.
- LIME (Ribeiro et al., 2016): modelo lineal local ajustado sobre versiones del fragmento con palabras
  quitadas; se explica sigma(f_k) porque LIME espera probabilidades.

Las palabras son las del texto separado por espacios (como lo parte el modelo en fragmentos). IG y SHAP dan
valores por token de sentencepiece; se suman a la palabra que contiene cada token usando los offsets del
tokenizador, así que los tres métodos quedan en el mismo vector de palabras y se pueden comparar.
"""

import numpy as np
import shap
import torch
from lime.lime_text import LimeTextExplainer
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

from src.labeling.agreement import CATEGORIES
from src.text.train_embeddings import ENCODER
from src.utils.seed import SEED
from src.xai.text_local import TextExplainer

PREFIX = "passage: "


class WordAttributions:
    def __init__(self, ex: TextExplainer, e_bar: np.ndarray):
        self.ex, self.e_bar, self.tok = ex, e_bar, ex.tokenizer
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.fast = SentenceTransformer(ENCODER, device=device)
        self.fast.max_seq_length = 512

    def score(self, texts, k: int) -> np.ndarray:
        e = self.fast.encode([PREFIX + t for t in texts], normalize_embeddings=True, batch_size=32)
        return (e - self.e_bar) @ self.ex.W[k]

    @staticmethod
    def char_to_word(text: str) -> tuple[list[str], np.ndarray]:
        words, owner, pos = text.split(), np.full(len(text), -1), 0
        for i, w in enumerate(words):
            start = text.index(w, pos)
            owner[start:start + len(w)] = i
            pos = start + len(w)
        return words, owner

    @staticmethod
    def to_words(offsets, values, owner: np.ndarray, n_words: int, shift: int = 0) -> np.ndarray:
        out = np.zeros(n_words)
        for (a, b), v in zip(offsets, values):
            a, b = a - shift, b - shift
            if b <= 0 or a >= len(owner):  # tokens especiales (0, 0) y prefijo "passage: "
                continue
            idx = owner[max(a, 0):b]
            idx = idx[idx >= 0]
            if len(idx):
                out[idx[0]] += v
        return out

    def ig(self, text: str, category: str, n_steps: int = 50) -> tuple[np.ndarray, float]:
        words, owner = self.char_to_word(text)
        df = self.ex.integrated_gradients(text, category, n_steps=n_steps)
        enc = self.tok(PREFIX + text, truncation=True, max_length=512, return_offsets_mapping=True)
        assert len(enc["input_ids"]) == len(df), "IG y el tokenizador no coinciden"
        return self.to_words(enc["offset_mapping"], df["ig"].values, owner, len(words), len(PREFIX)), df.attrs["convergence_delta"]

    def shap(self, text: str, category: str, max_evals: int = 500) -> np.ndarray:
        words, owner = self.char_to_word(text)
        k = CATEGORIES.index(category)
        explainer = shap.Explainer(lambda t: self.score(list(t), k), shap.maskers.Text(self.tok))
        sv = explainer([text], max_evals=max_evals, silent=True)
        tokens, values = np.asarray(sv.data[0]), np.asarray(sv.values[0])
        values = values[tokens != ""]  # sin tokens especiales
        enc = self.tok(text, add_special_tokens=False, truncation=True, max_length=510, return_offsets_mapping=True)
        n = min(len(values), len(enc["offset_mapping"]))
        return self.to_words(enc["offset_mapping"][:n], values[:n], owner, len(words))

    def lime(self, text: str, category: str, num_samples: int = 500) -> np.ndarray:
        words, _ = self.char_to_word(text)
        k = CATEGORIES.index(category)

        def proba(texts):
            p = 1 / (1 + np.exp(-self.score(list(texts), k)))
            return np.c_[1 - p, p]

        explainer = LimeTextExplainer(split_expression=r"\s+", bow=False, random_state=SEED, class_names=["no", "sí"])
        exp = explainer.explain_instance(text, proba, num_features=len(words), num_samples=num_samples, labels=(1,))
        weights = dict(exp.as_map()[1])
        return np.array([weights.get(i, 0.0) for i in range(len(words))])

    @staticmethod
    def agreement(a: np.ndarray, b: np.ndarray, top: int = 10) -> dict:
        overlap = len(set(np.argsort(-a)[:top]) & set(np.argsort(-b)[:top]))
        return {"spearman": float(spearmanr(a, b)[0]), "top10": overlap}
