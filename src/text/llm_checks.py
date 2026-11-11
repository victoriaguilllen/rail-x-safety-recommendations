"""Comprobaciones de la ventaja del LLM lector (src.text.llm_compare): ¿criterio compartido o memoria?

Sospechas:
1. Criterio compartido: la mayoría de etiquetas las puso un LLM leyendo las recomendaciones, así que un LLM
   que lee el informe podría acertar por pensar como el etiquetador. Prueba: evaluar en los 25 informes de
   test que tienen anotación manual, con las etiquetas manuales y con las del LLM etiquetador.
2. Memoria (contaminación): los informes de la CIAF son públicos y pueden estar en el entrenamiento del LLM.
   Pruebas:
   a. Sonda solo con identificación (id ERAIL, fecha y lugar, sin texto ni tipo de suceso): el LLM dice qué
      recuerda y da probabilidades. Si recordara los informes, acertaría muy por encima de la línea base.
   b. Sonda con el título ERAIL (tipo de suceso + fecha + lugar): cuánto se puede adivinar sin el texto.
   c. Por fecha de publicación: los informes enviados a la ERA desde 2025 difícilmente están en su
      entrenamiento; si la ventaja viniera de la memoria, caería en ellos.
   Líneas base: prevalencia de 2006-2015 como probabilidad constante, "todo positivo" y una regresión
   logística que solo ve el tipo de suceso de ERAIL (one-hot, entrenada con 2006-2015 como el principal):
   mide cuánto aporta el texto además del tipo de suceso. El título ERAIL no forma parte de la entrada del
   modelo (es un metadato en inglés); el texto sí describe el suceso, que es información legítima.

Las sondas se hicieron con subagentes de Claude Code (Claude Opus 5.5, 10/11/2026), sin acceso a otros
ficheros ni a internet; sus salidas están en annotations/llm_memory_probe_*.csv.

Uso:
    python -m src.text.llm_checks

Salida: reports/text_llm_checks.csv
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder

from src.labeling.agreement import CATEGORIES
from src.text.train_baseline import ANGROIS, DATA, metrics
from src.utils.seed import SEED

ERAIL = "data/raw/era/erail_database.xlsx"
N_BOOT = 1000


def report_labels(recs: pd.DataFrame) -> pd.DataFrame:
    out = {o: [int(c in set(g["label_main"].dropna()) | set(g["label_secondary"].dropna())) for c in CATEGORIES]
           for o, g in recs.groupby("occurrence_id")}
    return pd.DataFrame.from_dict(out, orient="index", columns=CATEGORIES)


def type_only(data: pd.DataFrame, inv: pd.DataFrame) -> np.ndarray:
    """Probabilidades en test de una LR por categoría con solo el tipo de suceso de ERAIL (train 2006-2015)."""
    typ = np.array(inv.reindex(data["occurrence_id"])["Occurrence type"].fillna("NA").astype(str).tolist()).reshape(-1, 1)
    years, Y = data["year"].values, data[CATEGORIES].values
    trva, te = years <= 2015, years >= 2016
    enc = OneHotEncoder(handle_unknown="ignore").fit(typ[trva])
    A, B = enc.transform(typ[trva]), enc.transform(typ[te])
    return np.column_stack([LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(A, Y[trva, k])
                            .predict_proba(B)[:, 1] for k in range(len(CATEGORIES))])


def main() -> None:
    full = pd.read_parquet(DATA)
    data = full[full["occurrence_id"] != ANGROIS].reset_index(drop=True)
    te = data[data["year"] >= 2016].reset_index(drop=True)
    ids, Y = te["occurrence_id"].values, te[CATEGORIES].values
    prev = data.loc[data["year"] <= 2015, CATEGORIES].mean().values
    inv = pd.read_excel(ERAIL, sheet_name="Investigations")
    inv = inv[inv["Country"] == "Spain"].drop_duplicates("ERAIL Occurrence").set_index("ERAIL Occurrence")
    load = lambda f: pd.read_csv(f).set_index("occurrence_id").reindex(ids)[CATEGORIES].fillna(0).values
    P = {"principal e5 (train+val, recencia)": np.load("reports/text_embeddings_trva_test_proba.npy"),
         "LLM lector (texto completo)": load("annotations/llm_report_predictions.csv"),
         "LLM solo identificación (fecha y lugar)": load("annotations/llm_memory_probe_identificacion.csv"),
         "LLM solo título ERAIL (tipo + fecha + lugar)": load("annotations/llm_memory_probe_titulo.csv"),
         "línea base: LR con solo el tipo de suceso ERAIL": type_only(data, inv),
         "línea base: prevalencia 2006-2015": np.tile(prev, (len(ids), 1)),
         "línea base: todo positivo": np.ones(Y.shape)}
    boot = [np.random.default_rng(SEED + i).integers(0, len(ids), len(ids)) for i in range(N_BOOT)]
    rows = []

    # 2a-2b. Sondas de memoria frente a líneas base y al texto completo
    for name, Q in P.items():
        s = metrics(Y, Q)[0]
        rows.append({"prueba": "memoria: sin texto", "modelo": name, "etiquetas": "finales", "n": len(ids),
                     "f1_macro": s["f1_macro"], "f1_micro": s["f1_micro"], "roc_auc_macro": s["roc_auc_macro"]})
    # ¿Cuánto aporta el texto además del tipo de suceso? Diferencia de AUC macro, bootstrap pareado
    auc = lambda Yt, Qt: metrics(Yt, Qt)[0]["roc_auc_macro"]
    E, T = P["principal e5 (train+val, recencia)"], P["línea base: LR con solo el tipo de suceso ERAIL"]
    d = np.array([auc(Y[b], E[b]) - auc(Y[b], T[b]) for b in boot])
    rows.append({"prueba": "aporte del texto sobre el tipo de suceso", "modelo": "principal e5 - solo tipo (AUC macro)",
                 "etiquetas": "finales", "n": len(ids), "ventaja_vs_e5": d.mean(),
                 "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5)})

    # 1. Etiquetas manuales frente a etiquetas del LLM etiquetador
    man = report_labels(pd.read_csv("annotations/manual_annotation.csv"))
    llm = report_labels(pd.read_csv("annotations/labels_recs_llm.csv"))
    sub = np.array([i for i, o in enumerate(ids) if o in man.index])
    labels = {"manuales": man.loc[ids[sub]].values, "LLM etiquetador": llm.loc[ids[sub]].values}
    bsub = [np.random.default_rng(SEED + i).integers(0, len(sub), len(sub)) for i in range(N_BOOT)]
    for lab, Yl in labels.items():
        for name in ("principal e5 (train+val, recencia)", "LLM lector (texto completo)"):
            Q = P[name][sub]
            s = metrics(Yl, Q)[0]
            row = {"prueba": "criterio compartido", "modelo": name, "etiquetas": lab, "n": len(sub),
                   "f1_macro": s["f1_macro"], "f1_micro": s["f1_micro"], "roc_auc_macro": s["roc_auc_macro"]}
            if name.startswith("LLM"):
                f1 = lambda Yt, Qt: metrics(Yt, Qt)[0]["f1_macro"]
                Qe = P["principal e5 (train+val, recencia)"][sub]
                d = np.array([f1(Yl[b], Q[b]) - f1(Yl[b], Qe[b]) for b in bsub])
                row |= {"ventaja_vs_e5": d.mean(), "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5)}
            rows.append(row)
    print(f"Acuerdo etiquetas manuales / LLM etiquetador en {len(sub)} informes de test: "
          f"{(labels['manuales'] == labels['LLM etiquetador']).mean():.3f} de las celdas")

    # 2c. Por fecha de envío del informe final a la ERA
    sent = pd.to_datetime(inv.reindex(ids)["Date of sending the final report to ERA"], errors="coerce")
    for grupo, m in {"enviado a la ERA desde 2025": (sent >= "2025-01-01").values,
                     "resto": ~(sent >= "2025-01-01").values}.items():
        for name in ("principal e5 (train+val, recencia)", "LLM lector (texto completo)"):
            rows.append({"prueba": "memoria: fecha de publicación", "modelo": name, "etiquetas": grupo, "n": int(m.sum()),
                         "f1_micro": f1_score(Y[m], P[name][m] >= 0.5, average="micro", zero_division=0)})

    out = pd.DataFrame(rows)
    out.to_csv("reports/text_llm_checks.csv", index=False)
    print(out.round(3).to_string(index=False))
    probe = pd.read_csv("annotations/llm_memory_probe_identificacion.csv")
    print("\nSonda de identificación, ¿recuerda el informe?:", probe["recuerda"].value_counts().to_dict())


if __name__ == "__main__":
    main()
