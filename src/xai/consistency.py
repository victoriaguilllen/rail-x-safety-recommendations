"""Contribución propia (sección 6.3): consistencia de las explicaciones entre modalidades en FRA.

Sobre los mismos accidentes FRA hay dos modelos de familia de causa (T, H, S, E, M):
- tabular: el LightGBM honesto del módulo A (condiciones previas al accidente);
- texto: TF-IDF + regresión logística multinomial sobre la narrativa del accidente.

Para comparar sus explicaciones hay que llevarlas a un espacio común. Cada variable tabular y cada término
de la narrativa se asigna a un **dominio de evidencia** con el mismo nombre que las familias (vía,
humano, señalización, material, externo), o a "contexto" (fecha, lugar, ferrocarril: no describen una causa)
o a "sin dominio" (términos que no están en el léxico). Las asignaciones son decisiones explícitas, definidas
abajo, y discutibles. Para cada accidente y su familia real:
- tabular: TreeSHAP (log-odds de la clase) sumado por dominio;
- texto: contribución exacta de la regresión logística (tf-idf x coeficiente de la clase) sumada por dominio.

Se mide:
1. Acuerdo por registro: Spearman entre los 5 dominios y coincidencia del dominio principal.
2. Alineación con la causa: ¿el dominio con más atribución coincide con la familia real?
3. Peso del contexto: fracción de la atribución absoluta en variables de contexto o en términos sin dominio.
4. Acuerdo global por clase (atribución media por dominio) y análisis de los casos de desacuerdo.

Advertencia: la narrativa se escribe después del accidente y suele nombrar la causa, así que el modelo de
texto tiene información que el tabular honesto no tiene, por construcción. Parte del desacuerdo viene
de ahí y es un resultado en sí: las dos modalidades no explican lo mismo.

Robustez de la asignación: se repite todo con dos léxicos (automático desde las descripciones oficiales de
los códigos de causa FRA, que es el principal, y uno manual) y con un control de dominios permutados, que
debería dar acuerdo y alineación de azar.

Uso:
    python -m src.xai.consistency

Salidas:
    reports/consistency_metrics.csv, reports/consistency_by_class.csv, reports/consistency_records.csv,
    reports/consistency_disagreements.csv, reports/figures/consistency_heatmap.png
"""

import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from src.tabular import feature_sets as fs
from src.tabular.prepare_fra import CSV, build_features, load_raw
from src.tabular.train_fra import CLASSES, SPLITS
from src.utils.seed import SEED, set_seed
from src.xai.fra_shap import shap_values

DOMAINS = ["T", "H", "S", "E", "M"]
GROUPS = DOMAINS + ["contexto"]
N_SAMPLE = 3000
N_PERMUTATIONS = 20
STOPWORDS = {"other", "provide", "detailed", "description", "narrative", "code", "codes", "use", "used", "results",
             "result", "with", "from", "that", "than", "when", "into", "this", "were", "only", "including", "e.g."}
C_GRID = [0.3, 1, 3, 10]

FEATURE_DOMAIN = {
    "T": ["Track Type", "Track Class", "Track Density", "Gross Tonnage", "Maximum Speed"],
    "H": ["Train Speed", "Recorded Estimated Speed", "Engineers On Duty", "Firemen On Duty", "Conductors On Duty",
          "Brakemen On Duty", "Hours Engineers On Duty", "Minutes Engineers On Duty", "Hours Conductors On Duty",
          "Minutes Conductors On Duty", "Remote Control Locomotive"],
    "S": ["Signalization", "Method of Operation"],
    "E": ["Equipment Type", "Equipment Attended", "Head End Locomotives", "Mid Train Manual Locomotives",
          "Mid Train Remote Locomotives", "Rear End Manual Locomotives", "Rear End Remote Locomotives",
          "Loaded Freight Cars", "Loaded Passenger Cars", "Empty Freight Cars", "Empty Passenger Cars", "Cabooses",
          "Hazmat Cars"],
    "M": ["Weather Condition", "Visibility", "Temperature"],
}  # el resto (año, mes, día, hora, estado, distrito, ferrocarril, sentido, pasajeros) -> contexto

# Léxico de la narrativa. Se excluyen a propósito términos ambiguos: "switch" (defecto de aguja = T o aguja mal
# alineada por la tripulación = H), "truck" (bogie = E o camión = M), "brake" (fallo = E o freno no aplicado = H),
# "derail" (dispositivo descarrilador o "derailed").
TERM_DOMAIN = {
    "S": r"signal|signals|dispatcher|interlocking|ptc|aspect|warrant|cab signal|block",
    "E": r"wheel|wheels|axle|axles|bearing|bearings|journal|coupler|couplers|knuckle|drawbar|sideframe|side frame"
         r"|bolster|flange|flanges|air hose|hot box|overheated|draft gear|center plate|brake rigging",
    "T": r"rail|rails|track|gauge|joint|joints|weld|welds|tie|ties|ballast|frog|crosslevel|cross level|alignment"
         r"|sun kink|kink|spike|spikes|turnout|buckled|buckle|geometry|roadbed|subgrade",
    "H": r"failed|crew|engineer|conductor|operator|improperly|improper|shove|shoving|protect|excessive speed|rule"
         r"|rules|handbrake|handbrakes|hand brake|hand brakes|foreman|employee|employees|inattention|fatigue|lined",
    "M": r"crossing|vehicle|auto|automobile|semi|trespasser|pedestrian|wind|winds|flood|flooding|debris|obstruction"
         r"|vandal|vandalism|vandals|tornado|snow|ice|storm|fire|highway|motorist",
}


def split_masks(year: pd.Series) -> dict[str, np.ndarray]:
    return {name: year.between(a, b).values for name, (a, b) in SPLITS.items()}


def manual_lexicon() -> dict[str, str]:
    """Palabra -> dominio a partir de TERM_DOMAIN (las expresiones de dos palabras se tratan aparte)."""
    return {w: d for d, p in TERM_DOMAIN.items() for w in p.split("|")}


def code_lexicon(min_codes: int = 2, purity: float = 0.8) -> dict[str, str]:
    """Léxico automático a partir de las descripciones oficiales de los códigos de causa FRA.

    Una palabra (>= 4 letras) pertenece al dominio F si aparece en >= `min_codes` códigos distintos y en al
    menos `purity` de ellos el código es de la familia F. No usa las narrativas ni el modelo de texto, así que
    evaluar con él no es circular.
    """
    raw = pd.read_csv(CSV, dtype=str, low_memory=False, usecols=["Accident Cause Code", "Accident Cause"])
    codes = raw.dropna().drop_duplicates("Accident Cause Code")
    codes = codes[codes["Accident Cause Code"].str[0].isin(DOMAINS)]
    rows = []
    for code, desc in zip(codes["Accident Cause Code"], codes["Accident Cause"]):
        desc = re.sub(r"\(.*?narrative\)", " ", desc.lower())
        for w in set(re.findall(r"[a-z]{4,}", desc)) - STOPWORDS:
            rows.append((w, code[0]))
    words = pd.DataFrame(rows, columns=["word", "family"])
    counts = pd.crosstab(words["word"], words["family"])
    total = counts.sum(axis=1)
    share = counts.div(total, axis=0)
    keep = (total >= min_codes) & (share.max(axis=1) >= purity)
    return share[keep].idxmax(axis=1).to_dict()


def term_domains(vocab: np.ndarray, lexicon: dict[str, str]) -> np.ndarray:
    """Dominio de cada término del vocabulario ("" si ninguna de sus palabras está en el léxico).

    Un bigrama toma el dominio de su primera palabra con dominio; las expresiones de dos palabras del léxico
    manual ("air hose", "excessive speed"...) se buscan enteras primero.
    """
    phrases = {k: v for k, v in lexicon.items() if " " in k}
    out = []
    for term in vocab:
        if term in phrases:
            out.append(phrases[term])
            continue
        out.append(next((lexicon[w] for w in term.split() if w in lexicon), ""))
    return np.array(out)


def feature_groups(columns) -> np.ndarray:
    lookup = {f: d for d, feats in FEATURE_DOMAIN.items() for f in feats}
    return np.array([lookup.get(c, "contexto") for c in columns])


def group_sum(values: np.ndarray, groups: np.ndarray, names: list[str]) -> np.ndarray:
    """Suma columnas de `values` (n, p) por grupo -> (n, len(names))."""
    M = np.stack([(groups == g).astype(float) for g in names], axis=1)
    return values @ M


def fit_text_model(text: pd.Series, y: pd.Series, masks) -> tuple:
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_df=0.5, sublinear_tf=True,
                          max_features=50000, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")  # sin números ni IDs
    Xtr = vec.fit_transform(text[masks["train"]])
    Xva = vec.transform(text[masks["val"]])
    scores = {}
    for C in C_GRID:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, y[masks["train"]])
        scores[C] = f1_score(y[masks["val"]], m.predict(Xva), average="macro")
    best = max(scores, key=scores.get)
    print(f"Texto: F1 macro en validación por C {({k: round(v, 3) for k, v in scores.items()})} -> C = {best}")
    model = LogisticRegression(C=best, class_weight="balanced", max_iter=3000).fit(Xtr, y[masks["train"]])
    return vec, model


def evaluate(name, y_true, proba, classes) -> dict:
    pred = np.array(classes)[proba.argmax(1)]
    return {"modelo": name, "f1_macro": f1_score(y_true, pred, average="macro"),
            "roc_auc_ovr": roc_auc_score(y_true, proba, multi_class="ovr", labels=classes)}


def text_groups(contrib: sparse.csr_matrix, tdom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Contribuciones del texto sumadas por grupo (con signo y en valor absoluto); "" -> columna de contexto."""
    groups = np.where(tdom == "", "contexto", tdom)
    M = sparse.csr_matrix(np.stack([(groups == g) for g in GROUPS], 1).astype(float))
    return np.asarray((contrib @ M).todense()), np.asarray((abs(contrib) @ M).todense())


def agreement(tab_groups, txt_groups, txt_abs, y_s) -> dict:
    """Métricas por registro para una asignación de dominios dada."""
    D = len(DOMAINS)
    a, b = tab_groups[:, :D], txt_groups[:, :D]
    ev = np.abs(b).sum(1) > 0
    rho = np.array([spearmanr(a[i], b[i])[0] if ev[i] else np.nan for i in range(len(a))])
    top_tab, top_txt = np.array(DOMAINS)[a.argmax(1)], np.array(DOMAINS)[b.argmax(1)]
    return {"rho": rho, "ev": ev, "top_tab": top_tab, "top_txt": top_txt,
            "spearman": np.nanmean(rho),
            "same_top": (top_tab[ev] == top_txt[ev]).mean() * 100,
            "align_tab": (top_tab == y_s).mean() * 100,
            "align_txt": (top_txt[ev] == y_s[ev]).mean() * 100,
            "coverage": ev.mean() * 100,
            "unmapped": (txt_abs[:, -1] / np.maximum(txt_abs.sum(1), 1e-12)).mean() * 100}


def main() -> None:
    set_seed()
    rng = np.random.default_rng(SEED)
    df = load_raw()
    y = df["Accident Cause Code"].str[0]
    year = df["Date"].dt.year
    text = df["Narrative"].fillna("")
    masks = split_masks(year)

    # Modelos
    X_tab = build_features(df, leakage=False)
    tab = joblib.load("models/fra_lightgbm_honesto.joblib")
    assert list(tab.classes_) == CLASSES
    vec, txt = fit_text_model(text, y, masks)
    assert list(txt.classes_) == CLASSES

    test_idx = np.flatnonzero(masks["test"])
    perf = [evaluate("tabular (LightGBM honesto)", y.iloc[test_idx], tab.predict_proba(X_tab.iloc[test_idx]), CLASSES),
            evaluate("texto (narrativa, TF-IDF + LR)", y.iloc[test_idx],
                     txt.predict_proba(vec.transform(text.iloc[test_idx])), CLASSES)]

    # Atribuciones a la familia real en una muestra de test (se calculan una vez)
    idx = np.sort(rng.choice(test_idx, min(N_SAMPLE, len(test_idx)), replace=False))
    y_s = y.iloc[idx].values
    k_true = np.array([CLASSES.index(c) for c in y_s])
    sv = shap_values(tab, X_tab.iloc[idx])  # (n, p, clases)
    sv_true = sv[np.arange(len(idx)), :, k_true]
    fgroups = feature_groups(X_tab.columns)
    tab_groups, tab_abs = group_sum(sv_true, fgroups, GROUPS), group_sum(np.abs(sv_true), fgroups, GROUPS)

    Xt = vec.transform(text.iloc[idx])
    vocab = vec.get_feature_names_out()
    contrib = sparse.csr_matrix(Xt.multiply(txt.coef_[k_true]))  # tf-idf x coeficiente de la clase real

    # Léxicos: automático (códigos FRA, principal), manual y controles permutados
    lex_codes = code_lexicon()
    lexicons = {"códigos FRA": lex_codes, "manual": manual_lexicon()}
    print("Léxico de códigos FRA:", {d: sum(v == d for v in lex_codes.values()) for d in DOMAINS}, "palabras")
    for d in DOMAINS:
        print(f"  {d}: " + ", ".join(sorted(w for w, v in lex_codes.items() if v == d)[:25]))

    rows, results = [], {}
    for name, lex in lexicons.items():
        tdom = term_domains(vocab, lex)
        tg, ta = text_groups(contrib, tdom)
        r = agreement(tab_groups, tg, ta, y_s)
        results[name] = (r, tg, tdom)
        # control: mismas palabras, dominios barajados (texto) y variables con dominios barajados (tabular)
        perm = [agreement(group_sum(sv_true, rng.permutation(fgroups), GROUPS),
                          *text_groups(contrib, term_domains(vocab, dict(zip(lex, rng.permutation(list(lex.values())))))), y_s)
                for _ in range(N_PERMUTATIONS)]
        for key, label in [("same_top", "mismo dominio principal (%)"), ("spearman", "spearman medio entre dominios"),
                           ("align_tab", "dominio principal = familia real, tabular (%)"),
                           ("align_txt", "dominio principal = familia real, texto (%)"),
                           ("coverage", "registros con evidencia en el léxico (%)"),
                           ("unmapped", "peso de términos sin dominio en texto (% |contrib|)")]:
            rows.append({"lexico": name, "metrica": label, "valor": r[key],
                         "control_permutado": np.mean([p[key] for p in perm])})
    rows += [{"lexico": "-", "metrica": f"f1_macro_test {p['modelo']}", "valor": p["f1_macro"]} for p in perf]
    rows += [{"lexico": "-", "metrica": f"roc_auc_test {p['modelo']}", "valor": p["roc_auc_ovr"]} for p in perf]
    rows.append({"lexico": "-", "metrica": "peso del contexto en tabular (% |SHAP|)",
                 "valor": (tab_abs[:, -1] / tab_abs.sum(1)).mean() * 100})
    metrics = pd.DataFrame(rows)
    metrics.to_csv("reports/consistency_metrics.csv", index=False)
    print(metrics.round(2).to_string(index=False))

    # Resultados detallados con el léxico principal
    r, tg, tdom = results["códigos FRA"]
    D = len(DOMAINS)
    pred_tab = np.array(CLASSES)[tab.predict_proba(X_tab.iloc[idx]).argmax(1)]
    pred_txt = np.array(CLASSES)[txt.predict_proba(Xt).argmax(1)]
    records = pd.DataFrame({
        "row": idx, "familia": y_s, "pred_tabular": pred_tab, "pred_texto": pred_txt,
        "top_dominio_tabular": r["top_tab"], "top_dominio_texto": np.where(r["ev"], r["top_txt"], ""),
        "spearman_dominios": r["rho"], "contexto_tabular": tab_abs[:, -1] / tab_abs.sum(1),
        "top_variable_tabular": np.array(X_tab.columns)[sv_true.argmax(1)],
        "top_termino_texto": [vocab[contrib[i].toarray().argmax()] if contrib[i].nnz else "" for i in range(len(idx))],
        "narrativa": text.iloc[idx].str[:300].values,
    })
    for j, g in enumerate(DOMAINS):
        records[f"tab_{g}"], records[f"txt_{g}"] = tab_groups[:, j], tg[:, j]
    records.to_csv("reports/consistency_records.csv", index=False)

    by_rows = []
    for c in CLASSES:
        m = y_s == c
        ta, tx = tab_groups[m, :D].mean(0), tg[m, :D].mean(0)
        row = {"familia": c, "n": int(m.sum()), "spearman_global": spearmanr(ta, tx)[0],
               "top_tabular": DOMAINS[ta.argmax()], "top_texto": DOMAINS[tx.argmax()],
               "spearman_registro_medio": np.nanmean(r["rho"][m]),
               "acierto_dominio_tabular": (r["top_tab"][m] == c).mean(),
               "acierto_dominio_texto": (r["top_txt"][m & r["ev"]] == c).mean(),
               "variable_tabular_mas_frecuente": records.loc[m, "top_variable_tabular"].mode().iloc[0]}
        row.update({f"tab_{g}": v for g, v in zip(DOMAINS, ta)})
        row.update({f"txt_{g}": v for g, v in zip(DOMAINS, tx)})
        by_rows.append(row)
    by_class = pd.DataFrame(by_rows)
    by_class.to_csv("reports/consistency_by_class.csv", index=False)
    print(by_class[["familia", "n", "spearman_global", "top_tabular", "top_texto", "spearman_registro_medio",
                    "acierto_dominio_tabular", "acierto_dominio_texto", "variable_tabular_mas_frecuente"]].round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, prefix, title in [(axes[0], "tab", "Tabular (TreeSHAP)"), (axes[1], "txt", "Narrativa (LR)")]:
        M = by_class[[f"{prefix}_{g}" for g in DOMAINS]].values
        M = M / np.abs(M).max(axis=1, keepdims=True)  # escala por fila: importa el perfil, no la magnitud
        ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(D), DOMAINS)
        ax.set_yticks(range(len(CLASSES)), [f"{c} {fs.CAUSE_FAMILIES[c]}" for c in CLASSES])
        ax.set_xlabel("dominio de la evidencia"); ax.set_title(title)
        for i in range(len(CLASSES)):
            for j in range(D):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.suptitle("Atribución media a la familia real por dominio (normalizada por fila; léxico de códigos FRA)")
    fig.tight_layout()
    fig.savefig("reports/figures/consistency_heatmap.png", dpi=150)

    # Desacuerdos: ambos modelos aciertan la familia pero sus explicaciones apuntan a dominios distintos
    both_right = (records["pred_tabular"] == records["familia"]) & (records["pred_texto"] == records["familia"])
    dis = records[both_right & r["ev"] & (records["top_dominio_tabular"] != records["top_dominio_texto"])]
    dis.to_csv("reports/consistency_disagreements.csv", index=False)
    print(f"\nAmbos aciertan: {both_right.sum()}; de ellos con dominios principales distintos: {len(dis)}")
    print(pd.crosstab(dis["top_dominio_tabular"], dis["top_dominio_texto"]).to_string())
    print("\nVariable tabular principal en los desacuerdos:", dis["top_variable_tabular"].value_counts().head(6).to_dict())

    joblib.dump({"vectorizer": vec, "model": txt}, "models/fra_text_narrative.joblib")


if __name__ == "__main__":
    main()
