"""Figuras de ejemplos concretos de explicabilidad para el informe (report/figures/*_es.pdf y *_en.pdf).

Usa los análisis por informe que exporta src.web.export_reports (site/data/informes/<id>.json), así que las
figuras muestran exactamente lo mismo que la web.

1. memorizacion: palabras de caso en el top-10 de IG global por categoría, antes y después de anonimizar.
2. angrois: mapa de contribuciones de los 133 fragmentos de Angrois y contrafactual (probabilidad al quitar
   los fragmentos que más respaldan cada categoría real).
3. metodos: las palabras que más pesan en el mismo fragmento según IG, SHAP y LIME (Angrois, C6).
7. angrois_secciones: contribución exacta de hechos y análisis a cada categoría en Angrois, y probabilidades del
   modelo completo, del modelo de solo hechos y del LLM.
4. hueco: ES-451, un posible hueco de C7 que el propio informe justifica.
5. cascada: descomposición exacta de la puntuación de C2 en ES-10699, una recomendación con poco respaldo.
6. hechos: AUC por categoría con solo los hechos frente al informe completo (src.text.early_warning) y la nota
   de las primeras 24 horas de Urda leída por los dos modelos.

Uso:
    python -m src.report.figures
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = Path("report/figures")
REP = Path("site/data/informes")
CATS = [f"C{i}" for i in range(1, 8)]
NAMES = {"es": ["Infraestructura", "Señalización", "Material rodante", "Formación", "Procedimientos", "Gestión seguridad", "Pasos a nivel"],
         "en": ["Infrastructure", "Signalling", "Rolling stock", "Training", "Procedures", "Safety management", "Level crossings"]}
POS, NEG, MID, INK, INK2, INK3, LINE = "#e34948", "#2a78d6", "#f0efec", "#0b0b0b", "#52514e", "#7a7974", "#e2e0da"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # paleta categórica validada (orden fijo)
DIV = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
T = {
    "es": dict(case="Palabras de caso en el top-10", before="Texto original", after="Nombres anonimizados",
               frag="Fragmento (orden de lectura)", removed="Fragmentos quitados\n(los que más la respaldan)", p="Probabilidad",
               thr="umbral", ig="Integrated Gradients", shap="SHAP", lime="LIME", attr="Atribución",
               start="Informe típico", restp="Resto a favor", restn="Resto en contra", final="Puntuación final",
               logit="Puntuación (log-odds)", fr="Frag.", sections={"resumen": "resumen", "hechos": "hechos", "análisis": "análisis", "causas": "causas"},
               name="[nombre]", full="Informe completo", facts="Solo resumen y hechos", anal="Solo análisis y causas",
               auc="AUC en test (2016+)", urda="Nota de Urda (24 h)", sec_facts="Resumen y hechos", full_s="Modelo completo", facts_s="Modelo de hechos", sec_anal="Análisis",
               contrib_logit="Contribución a la puntuación (log-odds)"),
    "en": dict(case="Case words in the top-10", before="Original text", after="Anonymised names",
               frag="Chunk (reading order)", removed="Chunks removed\n(most supporting first)", p="Probability",
               thr="threshold", ig="Integrated Gradients", shap="SHAP", lime="LIME", attr="Attribution",
               start="Typical report", restp="Other chunks, for", restn="Other chunks, against", final="Final score",
               logit="Score (log-odds)", fr="Chunk", sections={"resumen": "summary", "hechos": "facts", "análisis": "analysis", "causas": "causes"},
               name="[name]", full="Full report", facts="Summary and facts only", anal="Analysis and causes only",
               auc="Test AUC (2016+)", urda="Urda note (24 h)", sec_facts="Summary and facts", full_s="Full model", facts_s="Facts-only model", sec_anal="Analysis",
               contrib_logit="Contribution to the score (log-odds)"),
}

plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": LINE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def load(oid: str) -> dict:
    return json.loads((REP / f"{oid}.json").read_text())


def counterfactual(R: dict, k: int, max_remove: int = 40) -> list[float]:
    C, b = np.array(R["contrib"]), np.array(R["b"])
    n = len(C)
    order = np.argsort(-C[:, k])
    out, keep = [], np.ones(n, bool)
    for t in range(min(max_remove, n - 1) + 1):
        if t:
            keep[order[t - 1]] = False
        out.append(1 / (1 + np.exp(-(b[k] + n / keep.sum() * C[keep, k].sum()))))
    return out


def fig_memorization(lang: str) -> None:
    t = T[lang]
    before = pd.read_csv("reports/text_global_memorization.csv").set_index("categoria")["palabras_de_caso_top10"]
    after = pd.read_csv("reports/text_global_memorization_anon.csv").set_index("categoria")["palabras_de_caso_top10"]
    fig, ax = plt.subplots(figsize=(5.2, 2.3))
    y = np.arange(7)
    ax.barh(y - 0.19, [before[c] for c in CATS], 0.36, color=INK3, label=f"{t['before']} (15/70)")
    ax.barh(y + 0.19, [after[c] for c in CATS], 0.36, color=SERIES[0], label=f"{t['after']} (5/70)")
    ax.set_yticks(y, [f"{c} {n}" for c, n in zip(CATS, NAMES[lang])])
    ax.invert_yaxis()
    ax.set_xlabel(t["case"])
    ax.set_xticks(range(0, 6))
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / f"memorizacion_{lang}.pdf")
    plt.close(fig)


def fig_angrois(lang: str) -> None:
    t = T[lang]
    R = load("ES-2566")
    C = np.array(R["contrib"])
    n = len(C)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.9, 1]})
    norm = C / np.abs(C).max(axis=0)
    a1.imshow(norm.T, aspect="auto", cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
    a1.set_yticks(range(7), [f"{c} {nm}" for c, nm in zip(CATS, NAMES[lang])])
    for k, c in enumerate(CATS):
        if c in R["labels"]:
            a1.get_yticklabels()[k].set_fontweight("bold")
    a1.set_xlabel(t["frag"])
    secs = R["sections"]
    if secs:
        start = 0
        for i in range(1, n + 1):
            if i == n or secs[i] != secs[start]:
                a1.annotate("", xy=(start - 0.5, -0.9), xytext=(i - 0.5, -0.9), arrowprops=dict(arrowstyle="-", color=INK3, lw=1.2), annotation_clip=False)
                if i - start > 8:
                    a1.text((start + i) / 2, -1.2, t["sections"][secs[start]], ha="center", va="bottom", color=INK2, fontsize=7.5)
                start = i
    a1.set_ylim(6.5, -1.6)
    for s in ["left", "bottom"]:
        a1.spines[s].set_visible(False)
    for j, c in enumerate([c for c in CATS if c in R["labels"]]):
        k = CATS.index(c)
        cf = counterfactual(R, k)
        a2.plot(range(len(cf)), cf, color=SERIES[j], lw=1.8)
        a2.text(len(cf) - 1 + 0.8, cf[-1], c, color=INK, fontsize=8, va="center")
    a2.axhline(0.5, color=INK3, ls=(0, (3, 3)), lw=0.9)
    a2.set_ylim(0.3, 0.62)
    a2.set_xlabel(t["removed"])
    a2.set_ylabel(t["p"])
    a2.grid(axis="y", color=LINE, lw=0.6)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / f"angrois_{lang}.pdf")
    plt.close(fig)


def word_bars(ax, words, vals, marked, title, t, top=8):
    agg = {}
    for i, (w, v) in enumerate(zip(words, vals)):
        key = t["name"] if i in marked else "".join(ch for ch in w.lower() if ch.isalnum())
        if len(key) > 1:
            agg[key] = agg.get(key, 0) + v
    best = sorted(agg.items(), key=lambda x: -x[1])[:top]
    ax.barh(range(len(best)), [v for _, v in best], color=POS, height=0.65)
    ax.set_yticks(range(len(best)), [w for w, _ in best])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    return [w for w, _ in best]


def fig_methods(lang: str, oid: str = "ES-2566", cat: str = "C6") -> None:
    t = T[lang]
    R = load(oid)
    ig = R["ig"][cat]   # IG, SHAP y LIME del mismo fragmento y el mismo modelo
    ch = R["chunks"][ig["chunk"]]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1))
    tops = [word_bars(ax, ch["w"], ig[m], set(ch["m"]), f"{t[m]}", t) for ax, m in zip(axes, ["ig", "shap", "lime"])]
    shared = set(tops[0]) & set(tops[1]) & set(tops[2])
    for ax in axes:
        for lbl in ax.get_yticklabels():
            if lbl.get_text() in shared:
                lbl.set_fontweight("bold")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / f"metodos_{lang}.pdf")
    plt.close(fig)
    a = ig["agree"]
    print(f"{oid} {cat}, fragmento {ig['chunk'] + 1}: Spearman IG-SHAP {a['ig_shap']['spearman']:.2f}, IG-LIME {a['ig_lime']['spearman']:.2f}, "
          f"SHAP-LIME {a['shap_lime']['spearman']:.2f}; comunes en los tres top-8: {sorted(shared)}")


def fig_angrois_sections(lang: str) -> None:
    t = T[lang]
    R = load("ES-2566")
    C, s = np.array(R["contrib"]), np.array(R["sections"])
    facts = C[np.isin(s, ["resumen", "hechos"])].sum(0)
    anal = C[s == "análisis"].sum(0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(7)
    a1.barh(y - 0.19, facts, 0.36, color=SERIES[1], label=t["sec_facts"])
    a1.barh(y + 0.19, anal, 0.36, color=SERIES[0], label=t["sec_anal"])
    a1.axvline(0, color=INK3, lw=0.8)
    a1.set_yticks(y, [f"{c} {n}" for c, n in zip(CATS, NAMES[lang])])
    for k, c in enumerate(CATS):
        if c in R["labels"]:
            a1.get_yticklabels()[k].set_fontweight("bold")
    a1.invert_yaxis()
    a1.set_xlabel(t["contrib_logit"])
    a1.grid(axis="x", color=LINE, lw=0.6)
    a1.set_axisbelow(True)
    a1.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2)
    P, H, L = np.array(R["proba"]), np.array(R["hechos"]), np.array(R["llm"]["proba"])
    for k in y:
        a2.plot([min(P[k], H[k], L[k]), max(P[k], H[k], L[k])], [k, k], color=LINE, lw=2, zorder=1)
    a2.scatter(P, y, color=SERIES[0], marker="o", s=26, zorder=3, edgecolor="white", linewidth=0.8, label=t["full_s"])
    a2.scatter(H, y, color=SERIES[1], marker="D", s=26, zorder=3, edgecolor="white", linewidth=0.8, label=t["facts_s"])
    a2.scatter(L, y, color=INK, marker="s", s=20, zorder=3, edgecolor="white", linewidth=0.8, label="LLM")
    a2.axvline(0.5, color=INK3, ls=(0, (3, 3)), lw=0.9)
    a2.set_xlim(0, 1)
    a2.set_xlabel(t["p"])
    a2.grid(axis="x", color=LINE, lw=0.6)
    a2.set_axisbelow(True)
    a2.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.6)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / f"angrois_secciones_{lang}.pdf")
    plt.close(fig)
    print(f"Angrois: hechos {np.round(facts, 2)}, análisis {np.round(anal, 2)}")


def fig_gap(lang: str) -> None:
    t = T[lang]
    R = load("ES-451")
    C = np.array(R["contrib"])
    k = CATS.index("C7")
    fig, ax = plt.subplots(figsize=(5.2, 1.6))
    col = C[:, k]
    ax.bar(range(len(col)), col, color=[POS if v > 0 else NEG for v in col], width=0.8)
    ax.axhline(0, color=INK3, lw=0.8)
    ax.set_xlabel(t["frag"])
    ax.set_ylabel("C7")
    ax.set_xticks(range(len(col)), [str(i + 1) for i in range(len(col))], fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"hueco_{lang}.pdf")
    plt.close(fig)
    print(f"ES-451: p(C7) = {R['proba'][k]:.2f}, {len(col)} fragmentos; secciones {R['sections']}")


def fig_waterfall(lang: str) -> None:
    t = T[lang]
    R = load("ES-10699")
    k = CATS.index("C2")
    C, b = np.array(R["contrib"])[:, k], R["b"][k]
    order = np.argsort(-C)
    pos = [i for i in order if C[i] > 0][:4]
    neg = [i for i in order[::-1] if C[i] < 0][:4]
    used = set(pos) | set(neg)
    secs = R["sections"] or [""] * len(C)
    sec = lambda i: t["sections"].get(secs[i], "")
    steps = [(t["start"], b)] + [(f"{t['fr']} {i + 1} · {sec(i)}", C[i]) for i in pos] + \
            [(t["restp"], C[[i for i in range(len(C)) if C[i] > 0 and i not in used]].sum())] + \
            [(f"{t['fr']} {i + 1} · {sec(i)}", C[i]) for i in neg] + \
            [(t["restn"], C[[i for i in range(len(C)) if C[i] < 0 and i not in used]].sum())]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    acc = 0
    for j, (lab, v) in enumerate(steps):
        a = 0 if j == 0 else acc
        acc = v if j == 0 else acc + v
        ax.barh(j, acc - a, left=a, color=INK3 if j == 0 else (POS if v > 0 else NEG), height=0.62)
    ax.barh(len(steps), acc, left=0, color=SERIES[0], height=0.62)
    ax.text(0.03, len(steps), f"p = {1 / (1 + np.exp(-acc)):.2f}".replace(".", "," if lang == "es" else "."),
            va="center", ha="left", fontsize=8, color=INK, fontweight="bold")
    ax.set_xlim(right=max(0.35, acc + 0.3))
    ax.axvline(0, color=INK3, ls=(0, (3, 3)), lw=0.9)
    ax.set_yticks(range(len(steps) + 1), [s for s, _ in steps] + [t["final"]])
    ax.invert_yaxis()
    ax.set_xlabel(t["logit"])
    ax.grid(axis="x", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / f"cascada_{lang}.pdf")
    plt.close(fig)
    print(f"ES-10699 C2: p = {R['proba'][k]:.2f}; a favor {[(i + 1, secs[i], round(C[i], 3)) for i in pos]}; en contra {[(i + 1, secs[i], round(C[i], 3)) for i in neg]}")


def fig_facts(lang: str) -> None:
    t = T[lang]
    auc = pd.read_csv("reports/text_early_warning_auc.csv", index_col=0)
    nota = pd.read_csv("reports/text_early_warning_nota.csv", index_col=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    y = np.arange(7)
    for col, lab, color, mk in [("completo", t["full"], SERIES[0], "o"), ("hechos", t["facts"], SERIES[1], "D"),
                                ("analisis_causas", t["anal"], SERIES[2], "s")]:
        a1.scatter(auc[col], y, color=color, marker=mk, s=26, label=lab, zorder=3, edgecolor="white", linewidth=0.8)
    for k in y:
        a1.plot([auc["hechos"].iloc[k], auc["completo"].iloc[k]], [k, k], color=LINE, lw=2, zorder=1)
    a1.axvline(0.5, color=INK3, ls=(0, (3, 3)), lw=0.9)
    a1.set_xlim(0.45, 1.0)
    a1.set_xlabel(t["auc"])
    a1.set_yticks(y, [f"{c} {n}" for c, n in zip(CATS, NAMES[lang])])
    a1.invert_yaxis()
    a1.grid(axis="x", color=LINE, lw=0.6)
    a1.set_axisbelow(True)
    for k in y:
        a2.plot([nota["completo"].iloc[k], nota["hechos"].iloc[k]], [k, k], color=LINE, lw=2, zorder=1)
    a2.scatter(nota["completo"], y, color=SERIES[0], marker="o", s=26, zorder=3, edgecolor="white", linewidth=0.8)
    a2.scatter(nota["hechos"], y, color=SERIES[1], marker="D", s=26, zorder=3, edgecolor="white", linewidth=0.8)
    a2.axvline(0.5, color=INK3, ls=(0, (3, 3)), lw=0.9)
    a2.set_xlim(0, 1)
    a2.set_xlabel(t["p"])
    a2.set_title(t["urda"], fontsize=8.5, color=INK, loc="left")
    a2.grid(axis="x", color=LINE, lw=0.6)
    a2.set_axisbelow(True)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", ncol=3, handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(w_pad=2, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / f"hechos_{lang}.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ["es", "en"]:
        fig_memorization(lang)
        fig_angrois(lang)
        fig_methods(lang)
        fig_gap(lang)
        fig_waterfall(lang)
        fig_facts(lang)
        fig_angrois_sections(lang)
    print(f"Figuras en {OUT}")


if __name__ == "__main__":
    main()
