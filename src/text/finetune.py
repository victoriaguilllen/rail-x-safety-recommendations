"""Fine-tuning de un transformer en español (módulo B), el «modelo principal» que sugiere la especificación.

Modelo: dccuchile/bert-base-spanish-wwm-cased (BETO). La especificación nombra también
PlanTL-GOB-ES/roberta-base-bne, pero su repositorio en Hugging Face está vacío (comprobado el 3/11/2026).

Los informes son mucho más largos que 512 tokens, así que:
1. Cada informe se parte en fragmentos de 200 palabras (los mismos que el modelo de embeddings).
2. Cada fragmento hereda las etiquetas de su informe y se entrena BETO completo con BCE multietiqueta
   (pos_weight = negativos/positivos en train, como el class_weight balanceado de la regresión).
   En cada época se muestrean como mucho 16 fragmentos por informe, para que los informes largos no dominen.
3. La probabilidad del informe es la media de las probabilidades de sus fragmentos.

Evaluación: el mismo split temporal (train 2006-2012, validación 2013-2015, test 2016+; Angrois fuera).
La época se elige con el F1 macro de validación (el test no elige nada). No se hace la CV de 5 folds:
costaría 5 entrenamientos más; la comparación con los demás modelos es en test, con bootstrap pareado.

Uso:
    python -m src.text.finetune          # ~20-30 min en un portátil con MPS

Después se reentrena con train + validación (2006-2015) con la misma época, que es como se usaría el modelo, y se
evalúa en test.

Salidas: reports/text_finetune.csv (métricas por época y comparación), reports/text_finetune_test_proba.npy,
    reports/text_finetune_val_proba.npy, reports/text_finetune_trva_test_proba.npy
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.labeling.agreement import CATEGORIES
from src.text.improve import N_BOOT, run
from src.text.train_baseline import ANGROIS, DATA, metrics, temporal_split
from src.text.train_embeddings import C_GRID, chunk, doc_vectors, encode_corpus
from src.text.train_embeddings import make_model as emb_model
from src.utils.seed import SEED, set_seed

MODEL = "dccuchile/bert-base-spanish-wwm-cased"
MAX_LEN = 384
BATCH = 8
EPOCHS = 4
LR = 2e-5
CHUNKS_PER_DOC = 16
OUT = Path("reports/text_finetune.csv")
VAL_PROBA = Path("reports/text_finetune_val_proba.npy")
TRVA_PROBA = Path("reports/text_finetune_trva_test_proba.npy")


def chunk_table(data: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    texts, owner = [], []
    for i, t in enumerate(data["text"]):
        for c in chunk(t):
            texts.append(c)
            owner.append(i)
    return texts, np.array(owner)


@torch.no_grad()
def predict_docs(model, tok, texts, owner, docs, device) -> np.ndarray:
    model.eval()
    idx = np.flatnonzero(np.isin(owner, docs))
    probs = np.zeros((len(idx), len(CATEGORIES)))
    for s in range(0, len(idx), 32):
        b = idx[s:s + 32]
        enc = tok([texts[j] for j in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        probs[s:s + len(b)] = torch.sigmoid(model(**enc).logits).float().cpu().numpy()
    return np.vstack([probs[owner[idx] == d].mean(0) for d in docs])


def train_beto(texts, owner, Y, docs, epochs, device, eval_docs=None, weights=None):
    """Entrena BETO desde cero con los informes `docs`; devuelve (modelo, tokenizer, filas por época, probas de eval por época)."""
    set_seed()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(CATEGORIES), problem_type="multi_label_classification").to(device)
    pos = Y[docs].sum(0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(docs) - pos) / np.maximum(pos, 1), device=device),
                                         reduction="none")
    w_doc = np.ones(len(Y), dtype=np.float32) if weights is None else weights.astype(np.float32)
    rng = np.random.default_rng(SEED)
    steps_per_epoch = int(np.ceil(sum(min(CHUNKS_PER_DOC, (owner == d).sum()) for d in docs) / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * epochs), steps_per_epoch * epochs)
    rows, evals = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        sample = np.concatenate([rng.permutation(np.flatnonzero(owner == d))[:CHUNKS_PER_DOC] for d in docs])
        sample = rng.permutation(sample)
        t0, total = time.time(), 0.0
        for s in range(0, len(sample), BATCH):
            b = sample[s:s + BATCH]
            enc = tok([texts[j] for j in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            per = loss_fn(model(**enc).logits, torch.tensor(Y[owner[b]], device=device)).mean(1)
            wb = torch.tensor(w_doc[owner[b]], device=device)
            loss = (per * wb).sum() / wb.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item() * len(b)
        row = {"epoca": epoch, "loss_train": total / len(sample), "min": (time.time() - t0) / 60}
        if eval_docs is not None:
            p = predict_docs(model, tok, texts, owner, eval_docs, device)
            evals.append(p)
            row |= {"f1_val": metrics(Y[eval_docs], p)[0]["f1_macro"], "auc_val": metrics(Y[eval_docs], p)[0]["roc_auc_macro"]}
        print(f"época {epoch}: " + " · ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "epoca"), flush=True)
        rows.append(row)
    return model, tok, rows, evals


def main() -> None:
    set_seed()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    full = pd.read_parquet(DATA)
    keep = (full["occurrence_id"] != ANGROIS).values
    data = full[keep].reset_index(drop=True)
    parts = temporal_split(data)
    tr, va, te = (parts[s].index.values for s in ("train", "val", "test"))
    Y = data[CATEGORIES].values.astype(np.float32)
    texts, owner = chunk_table(data)
    print(f"{len(texts)} fragmentos; idiomas: {data['language'].value_counts().to_dict()}")

    # 1. Entrenar con train (2006-2012) y elegir la época con el F1 de validación
    model, tok, rows, evals = train_beto(texts, owner, Y, tr, EPOCHS, device, eval_docs=va)
    epoch = int(np.argmax([r["f1_val"] for r in rows])) + 1
    f1_va = rows[epoch - 1]["f1_val"]
    np.save(VAL_PROBA, evals[epoch - 1])
    # El modelo de la última época no es el elegido: se reentrena hasta la época elegida para predecir el test
    model, tok, _, _ = train_beto(texts, owner, Y, tr, epoch, device)
    p_te = predict_docs(model, tok, texts, owner, te, device)
    np.save("reports/text_finetune_test_proba.npy", p_te)

    # 2. Protocolo de despliegue: reentrenar con train + validación (2006-2015), misma época, y evaluar en test
    trva = np.concatenate([tr, va])
    model, tok, _, _ = train_beto(texts, owner, Y, trva, epoch, device)
    p_te_trva = predict_docs(model, tok, texts, owner, te, device)
    np.save(TRVA_PROBA, p_te_trva)

    emb, di, _ = encode_corpus(full)
    e5 = run("e5-base", doc_vectors(emb, di, len(full))[keep], data, emb_model, C_GRID, parts)
    boot = [np.random.default_rng(SEED + i).integers(0, len(te), len(te)) for i in range(N_BOOT)]
    f1 = lambda Yt, P: metrics(Yt, P)[0]["f1_macro"]

    def row(name, P, ref, **extra):
        d = np.array([f1(Y[te][b], P[b]) - f1(Y[te][b], ref[b]) for b in boot])
        return {"modelo": name, **extra, "f1_test": f1(Y[te], P), "auc_test": metrics(Y[te], P)[0]["roc_auc_macro"],
                "dif_test_vs_e5": float(np.mean(d)), "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5),
                **{f"auc_test_{c}": metrics(Y[te], P)[1][c] for c in CATEGORIES}}

    summary = [
        row("BETO fine-tuning (época elegida en validación)", p_te, e5["test"], epoca=epoch, f1_val=f1_va),
        row("BETO reentrenado con train + validación (misma época)", p_te_trva, e5["test"], epoca=epoch),
        {"modelo": "e5-base + regresión logística (principal, solo train)", "f1_val": f1(Y[va], e5["val"]),
         "f1_test": f1(Y[te], e5["test"]), "auc_test": metrics(Y[te], e5["test"])[0]["roc_auc_macro"],
         **{f"auc_test_{c}": metrics(Y[te], e5["test"])[1][c] for c in CATEGORIES}},
    ]
    out = pd.concat([pd.DataFrame([{"modelo": "BETO fine-tuning", **r} for r in rows]), pd.DataFrame(summary)], ignore_index=True)
    out.to_csv(OUT, index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))

if __name__ == "__main__":
    main()
