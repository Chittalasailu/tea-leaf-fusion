"""E20: competing architectures next to the original models and the triple ensemble.

Uses the saved predictions of competitors.py (outputs_competitors/) and of tea_fusion.py / analysis.py.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import fusionlib as fl
from tea_models import LABELS, MODELS

OUT, A, C, R = Path("outputs"), Path("outputs/analysis"), Path("outputs_competitors"), Path("outputs/revision")
SEEDS = json.loads((OUT / "summary.json").read_text())["seeds"]
split = pd.read_csv(OUT / "split.csv")
y_val = split.loc[split.split == "val", "label"].to_numpy()
y_test = split.loc[split.split == "test", "label"].to_numpy()
y_ext = np.load(A / "external_labels.npy")
SHARED = sorted(set(y_ext.tolist()))
comp = json.loads((C / "summary.json").read_text())
COMP = list(dict.fromkeys(k.rsplit("_seed", 1)[0] for k in comp))
CLABEL = {k.rsplit("_seed", 1)[0]: v["model"] for k, v in comp.items()}


def load(name, s):
    if name in MODELS:
        z = np.load(OUT / f"probs_{name}_seed{s}.npz")
        return z["val"], z["test"], np.load(A / f"ext_probs_{name}_seed{s}.npy")
    z = np.load(C / f"probs_{name}_seed{s}.npz")
    return z["val"], z["test"], np.load(C / f"ext_probs_{name}_seed{s}.npy")


def triple(s):
    parts = [load(m, s) for m in MODELS]
    w = fl.accuracy_weights([p[0] for p in parts], y_val)
    return tuple(fl.weighted_average([p[i] for p in parts], w) for i in range(3))


def metrics(pv, pt, pe):
    t = fl.fit_temperature(pv, y_val)
    st = fl.selective_stats(pe, y_ext, fl.advise(pe, 0.8))
    return {"acc": accuracy_score(y_test, pt.argmax(1)) * 100, "f1": f1_score(y_test, pt.argmax(1), average="macro") * 100,
            "ext_acc": accuracy_score(y_ext, pe.argmax(1)) * 100,
            "ext_f1": f1_score(y_ext, pe.argmax(1), labels=SHARED, average="macro", zero_division=0) * 100,
            "ece": fl.ece(pt, y_test), "ext_ece": fl.ece(pe, y_ext), "T": t,
            "ext_advised": st["coverage"] * 100, "ext_wrong_advice": st["wrong_advice"] * 100,
            "ext_aurc": fl.aurc(pe.max(1), pe.argmax(1) == y_ext)}


rows = []
entries = [(m, LABELS[m], "original") for m in MODELS] + [(c, CLABEL[c], "competitor") for c in COMP] + [("triple", "CNN + DenseNet121 + VGG16", "ensemble")]
for name, label, kind in entries:
    for s in SEEDS:
        if name in COMP and not (C / f"ext_probs_{name}_seed{s}.npy").exists():
            continue
        p = triple(s) if name == "triple" else load(name, s)
        rows.append({"model": label, "kind": kind, "seed": s, **metrics(*p)})
df = pd.DataFrame(rows)
df.to_csv(R / "e20_competitors_all_seeds.csv", index=False)
g = df.drop(columns="seed").groupby(["model", "kind"], sort=False)
mean, sd = g.mean(), g.std()
tab = mean.copy()
for c in ["acc", "f1", "ext_acc", "ext_f1", "ext_wrong_advice"]:
    tab[c] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(mean[c], sd[c])]
tab["seeds"] = g.size()
params = {v["model"]: v["parameters"] for v in comp.values()}
minutes = df.assign(m=0).groupby("model").size()
tab["params_M"] = [params.get(m, np.nan) / 1e6 if m in params else np.nan for m, _ in tab.index]
tab = tab.reset_index()
tab.to_csv(R / "e20_competitors.csv", index=False)
print(tab[["model", "seeds", "acc", "f1", "ext_acc", "ext_f1", "ext_wrong_advice", "ece", "ext_ece", "ext_aurc"]].to_string(index=False))

# McNemar: triple ensemble vs each competitor, per seed (in-domain and unseen)
sig = []
for c in COMP:
    pin, pex = [], []
    for s in SEEDS:
        if not (C / f"ext_probs_{c}_seed{s}.npy").exists():
            continue
        _, tt, te = triple(s)
        _, ct, ce = load(c, s)
        pin.append(fl.mcnemar(tt.argmax(1) == y_test, ct.argmax(1) == y_test)[2])
        pex.append(fl.mcnemar(te.argmax(1) == y_ext, ce.argmax(1) == y_ext)[2])
    sig.append({"competitor": CLABEL[c], "p_in": " / ".join(f"{p:.3f}" for p in pin), "p_unseen": " / ".join(f"{p:.3f}" for p in pex)})
pd.DataFrame(sig).to_csv(R / "e20_mcnemar.csv", index=False)
print(pd.DataFrame(sig).to_string(index=False))

# in-domain vs unseen accuracy
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 5))
col = {"original": "#2b5876", "competitor": "#c0504d", "ensemble": "#1d3c52"}
for (m, kind), r in mean.iterrows():
    ax.errorbar(r.acc, r.ext_acc, xerr=sd.loc[(m, kind), "acc"], yerr=sd.loc[(m, kind), "ext_acc"], fmt="*" if kind == "ensemble" else "o",
                ms=11 if kind == "ensemble" else 7, color=col[kind], capsize=2)
    off = {"ViT-B/16": (-48, 6), "EfficientNet-B0": (6, -12), "DenseNet121": (-62, 6), "CNN + DenseNet121 + VGG16": (6, -12)}.get(m, (5, 4))
    ax.annotate(m.replace("CNN + DenseNet121 + VGG16", "Triple ensemble"), (r.acc, r.ext_acc), xytext=off, textcoords="offset points", fontsize=8)
ax.set(xlabel="teaLeafBD test accuracy (%)", ylabel="TeaLeafDiseaseBD accuracy, no retraining (%)")
ax.text(0.01, 0.98, "blue: original members, red: competing architectures, star: triple ensemble", transform=ax.transAxes, fontsize=8, va="top")
fig.tight_layout()
fig.savefig(R / "fig_competitors.png", dpi=300)
plt.close(fig)
