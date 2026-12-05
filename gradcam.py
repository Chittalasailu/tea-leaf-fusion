"""Grad-CAM of the seed-42 models: how much of the attention lies on the leaf, on teaLeafBD and on TeaLeafDiseaseBD.

For each image, the Grad-CAM of the predicted class is compared with the leaf mask of leafmask.py:
leaf share = sum(cam * mask) / sum(cam). A model that ignores the background has a leaf share close to 1;
uniform attention gives a leaf share equal to the leaf's share of the image.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from inference import load_image, to_tensor
from leafmask import leaf_mask
from tea_models import LABELS, MODELS, build

OUT, A, R = Path("outputs"), Path("outputs/analysis"), Path("outputs/revision")
torch.set_num_threads(int(os.environ.get("TEA_THREADS", "4")))
N_EXT = int(os.environ.get("TEA_CAM_EXT", "1200"))
split = pd.read_csv(OUT / "split.csv")
test = split[split.split == "test"].reset_index(drop=True)
CLASSES = [c.split(". ", 1)[-1] for c in sorted(split.cls.unique())]
ext = np.load(A / "external_cache.npz")
rng = np.random.default_rng(0)
ext_idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(ext["y"] == c), N_EXT // 6, replace=False)
                                  for c in sorted(set(ext["y"].tolist()))]))
data = {"teaLeafBD": ([np.asarray(load_image(p)) for p in test.path], test.label.to_numpy()),
        "TeaLeafDiseaseBD": (list(ext["X"][ext_idx]), ext["y"][ext_idx])}
masks = {k: np.stack([leaf_mask(im) for im in v[0]]) for k, v in data.items()}
# the 7x7 Grad-CAM grid of DenseNet121/VGG16 is coarse (one cell = 32 px), so also count a 24 px band around the leaf
from scipy import ndimage
near = {k: np.stack([ndimage.binary_dilation(mk, iterations=24) for mk in v]) for k, v in masks.items()}


def split_forward(m, net):
    """Returns f(x) -> (feature map used for Grad-CAM, logits)."""
    if m == "cnn":
        return lambda x: (lambda f: (f, net.head(net.features[27:](f))))(net.features[:27](x))
    if m == "vgg16":
        return lambda x: (lambda f: (f, net.classifier(torch.flatten(net.avgpool(net.features[30:](f)), 1))))(net.features[:30](x))
    return lambda x: (lambda r: (r, net.classifier(torch.flatten(F.adaptive_avg_pool2d(r, 1), 1))))(F.relu(net.features(x)))


def gradcam(fwd, x):
    a, out = fwd(x)
    pred = out.argmax(1)
    g, = torch.autograd.grad(out.gather(1, pred[:, None]).sum(), a)
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(256, 256), mode="bilinear", align_corners=False)[:, 0]
    return cam.detach().numpy(), pred.numpy()


rows, keep = [], {}
for m in MODELS:
    net, _ = build(m, 7, pretrained=False)
    net.load_state_dict(torch.load(OUT / f"{m}_seed42.pt", map_location="cpu", weights_only=True))
    net.eval()
    for mod in net.modules():
        if isinstance(mod, torch.nn.ReLU):
            mod.inplace = False
    fwd = split_forward(m, net)
    for dname, (imgs, y) in data.items():
        cams, preds = [], []
        for i in range(0, len(imgs), 32):
            c, pr = gradcam(fwd, to_tensor(imgs[i:i + 32]))
            cams.append(c)
            preds.append(pr)
        cams, preds = np.concatenate(cams), np.concatenate(preds)
        mk = masks[dname]
        tot = np.clip(cams.sum((1, 2)), 1e-12, None)
        share = (cams * mk).sum((1, 2)) / tot
        share_near = (cams * near[dname]).sum((1, 2)) / tot
        area = mk.mean((1, 2))
        area_near = near[dname].mean((1, 2))
        for k in range(len(y)):
            rows.append({"model": LABELS[m], "data": dname, "true": CLASSES[y[k]], "correct": bool(preds[k] == y[k]),
                         "leaf_share": share[k], "leaf_area": area[k], "near_share": share_near[k], "near_area": area_near[k]})
        keep[m, dname] = (cams, preds)
        print(m, dname, f"leaf share {share.mean():.3f} (leaf area {area.mean():.3f}), acc {(preds == y).mean():.3f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(R / "e19_gradcam.csv", index=False)
summ = df.groupby(["model", "data"]).agg(leaf_share=("leaf_share", "mean"), leaf_area=("leaf_area", "mean"),
                                         near_share=("near_share", "mean"), near_area=("near_area", "mean"), accuracy=("correct", "mean"),
                                         n=("correct", "size")).reset_index()
by_ok = df.groupby(["model", "data", "correct"]).leaf_share.mean().unstack().rename(columns={True: "share_correct", False: "share_wrong"})
summ = summ.merge(by_ok.reset_index(), on=["model", "data"])
summ["ratio"] = summ.leaf_share / summ.leaf_area
summ.round(4).to_csv(R / "e19_gradcam_summary.csv", index=False)
print(summ.round(3).to_string(index=False))

# examples: DenseNet121 on one image per shared class from each dataset
plt.rcParams.update({"font.family": "serif", "font.size": 9})
shared = [c for c in range(7) if c != 5]
fig, axes = plt.subplots(4, 6, figsize=(13, 9.2))
for r, dname in enumerate(data):
    imgs, y = data[dname]
    cams, preds = keep["densenet121", dname]
    for j, c in enumerate(shared):
        k = int(np.flatnonzero(y == c)[0])
        axes[2 * r, j].imshow(imgs[k])
        axes[2 * r + 1, j].imshow(imgs[k])
        axes[2 * r + 1, j].imshow(cams[k] / max(cams[k].max(), 1e-12), cmap="jet", alpha=0.45)
        axes[2 * r, j].set_title(CLASSES[c], fontsize=9)
        axes[2 * r + 1, j].set_xlabel(f"pred: {CLASSES[preds[k]]}", fontsize=8, color="green" if preds[k] == c else "red")
        for ax in (axes[2 * r, j], axes[2 * r + 1, j]):
            ax.set_xticks([])
            ax.set_yticks([])
    axes[2 * r, 0].set_ylabel(dname, fontsize=10)
    axes[2 * r + 1, 0].set_ylabel("Grad-CAM", fontsize=10)
fig.tight_layout()
fig.savefig(R / "fig_gradcam_examples.png", dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.8))
x = np.arange(len(MODELS))
for k, (dname, col) in enumerate([("teaLeafBD", "#2b5876"), ("TeaLeafDiseaseBD", "#c0504d")]):
    s = summ[summ.data == dname].set_index("model").loc[[LABELS[m] for m in MODELS]]
    ax.bar(x + (k - 0.5) * 0.38, s.leaf_share * 100, 0.38, color=col, label=f"{dname}: attention on leaf")
    ax.scatter(x + (k - 0.5) * 0.38, s.leaf_area * 100, color="k", marker="_", s=300, zorder=3, label="leaf area (uniform attention)" if k == 0 else None)
ax.set_xticks(x, [LABELS[m] for m in MODELS])
ax.set(ylabel="% of Grad-CAM mass / image area", ylim=(0, 100))
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=8)
fig.tight_layout()
fig.savefig(R / "fig_gradcam_share.png", dpi=300)
plt.close(fig)
(R / "e19_gradcam.json").write_text(json.dumps({"n_ext": int(len(ext_idx)), "n_test": int(len(test))}))
