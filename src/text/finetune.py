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
    python -m src.text.finetune          # ~30-60 min en un portátil con MPS

Salidas: reports/text_finetune.csv (métricas por época y comparación), reports/text_finetune_test_proba.npy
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

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(CATEGORIES), problem_type="multi_label_classification").to(device)
    pos = Y[tr].sum(0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / np.maximum(pos, 1), device=device))
    rng = np.random.default_rng(SEED)
    steps_per_epoch = int(np.ceil(sum(min(CHUNKS_PER_DOC, (owner == d).sum()) for d in tr) / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * EPOCHS), steps_per_epoch * EPOCHS)

    rows, best = [], (-1, None, None)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        sample = np.concatenate([rng.permutation(np.flatnonzero(owner == d))[:CHUNKS_PER_DOC] for d in tr])
        sample = rng.permutation(sample)
        t0, total = time.time(), 0.0
        for s in range(0, len(sample), BATCH):
            b = sample[s:s + BATCH]
            enc = tok([texts[j] for j in b], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
            loss = loss_fn(model(**enc).logits, torch.tensor(Y[owner[b]], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item() * len(b)
        p_va = predict_docs(model, tok, texts, owner, va, device)
        f1_va = metrics(Y[va], p_va)[0]["f1_macro"]
        rows.append({"modelo": "BETO fine-tuning", "epoca": epoch, "loss_train": total / len(sample),
                     "f1_val": f1_va, "auc_val": metrics(Y[va], p_va)[0]["roc_auc_macro"], "min": (time.time() - t0) / 60})
        print(f"época {epoch}: loss {total / len(sample):.3f} · F1 val {f1_va:.3f} · {(time.time() - t0) / 60:.1f} min")
        if f1_va > best[0]:
            best = (f1_va, epoch, predict_docs(model, tok, texts, owner, te, device))

    f1_va, epoch, p_te = best
    np.save("reports/text_finetune_test_proba.npy", p_te)
    emb, di, _ = encode_corpus(full)
    e5 = run("e5-base", doc_vectors(emb, di, len(full))[keep], data, emb_model, C_GRID, parts)
    boot = [np.random.default_rng(SEED + i).integers(0, len(te), len(te)) for i in range(N_BOOT)]
    f1 = lambda Yt, P: metrics(Yt, P)[0]["f1_macro"]
    d = np.array([f1(Y[te][b], p_te[b]) - f1(Y[te][b], e5["test"][b]) for b in boot])
    summary = [
        {"modelo": "BETO fine-tuning (época elegida en validación)", "epoca": epoch, "f1_val": f1_va,
         "f1_test": f1(Y[te], p_te), "auc_test": metrics(Y[te], p_te)[0]["roc_auc_macro"],
         "dif_test_vs_e5": float(np.mean(d)), "ic95_inf": np.percentile(d, 2.5), "ic95_sup": np.percentile(d, 97.5),
         **{f"auc_test_{c}": metrics(Y[te], p_te)[1][c] for c in CATEGORIES}},
        {"modelo": "e5-base + regresión logística (principal)", "f1_val": f1(Y[va], e5["val"]), "f1_test": f1(Y[te], e5["test"]),
         "auc_test": metrics(Y[te], e5["test"])[0]["roc_auc_macro"],
         **{f"auc_test_{c}": metrics(Y[te], e5["test"])[1][c] for c in CATEGORIES}},
    ]
    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(summary)], ignore_index=True)
    out.to_csv(OUT, index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
