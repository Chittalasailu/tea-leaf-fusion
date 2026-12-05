"""Competing architectures trained with the same protocol as tea_fusion.py (same split, augmentation,
optimiser, schedule, early stopping and seeds), then tested on teaLeafBD and, without retraining,
on TeaLeafDiseaseBD.

TEA_COMP_MODELS  comma-separated subset of COMPETITORS (default: all)
TEA_SEEDS        training seeds (default 42,7,123)
"""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.transforms import v2 as T

from inference import load_image

OUT, A = Path("outputs"), Path("outputs/analysis")
C = Path("outputs_competitors")
C.mkdir(exist_ok=True)
IMG, BATCH, EPOCHS, PATIENCE = 224, 32, 25, 6
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
SEEDS = [int(s) for s in os.environ.get("TEA_SEEDS", "42,7,123").split(",")]

# name -> (constructor, weights, function that swaps the classifier and returns (model, backbone params))
COMPETITORS = {
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT, "classifier.3"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT, "classifier.1"),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT, "classifier.2"),
    "swin_t": (models.swin_t, models.Swin_T_Weights.DEFAULT, "head"),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.DEFAULT, "heads.head"),
}
LABELS = {"mobilenet_v3_large": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T",
          "swin_t": "Swin-T", "vit_b_16": "ViT-B/16"}


def build(name, n, pretrained=True):
    ctor, weights, head = COMPETITORS[name]
    m = ctor(weights=weights if pretrained else None)
    parent = m
    *path, last = head.split(".")
    for p in path:
        parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
    old = parent[int(last)] if last.isdigit() else getattr(parent, last)
    new = nn.Linear(old.in_features, n)
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)
    head_ids = {id(p) for p in new.parameters()}
    return m, [p for p in m.parameters() if id(p) not in head_ids], list(new.parameters())


split = pd.read_csv(OUT / "split.csv")
y = torch.tensor(split.label.values)
idx = {s: np.flatnonzero(split.split.values == s) for s in ("train", "val", "test")}
print("loading teaLeafBD images", flush=True)
X = torch.stack([torch.from_numpy(np.asarray(load_image(p)).copy()).permute(2, 0, 1) for p in split.path])
ext = np.load(A / "external_cache.npz")
X_ext, y_ext = ext["X"], ext["y"]

train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.75, 1.0), antialias=True), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(20), T.ColorJitter(brightness=0.2), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
eval_tf = T.Compose([T.Resize(IMG, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
M_, S_ = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)


class Images(torch.utils.data.Dataset):
    def __init__(self, ids, tf):
        self.ids, self.tf = ids, tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        j = self.ids[i]
        return self.tf(X[j]), y[j]


def loader(part, seed=0):
    train = part == "train"
    return torch.utils.data.DataLoader(Images(idx[part], train_tf if train else eval_tf), batch_size=BATCH, shuffle=train,
                                       generator=torch.Generator().manual_seed(seed))


def run_epoch(model, data, opt=None):
    model.train(opt is not None)
    tot = cor = n = 0
    with torch.set_grad_enabled(opt is not None):
        for xb, yb in data:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            tot += loss.item() * len(yb)
            cor += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return tot / n, cor / n


@torch.no_grad()
def predict(model, part):
    model.eval()
    return torch.cat([F.softmax(model(xb.to(DEVICE)).float(), 1).cpu() for xb, _ in loader(part)]).numpy()


@torch.no_grad()
def predict_ext(model):
    # same as analysis.py, so the numbers are comparable with the three original models
    model.eval()
    out = []
    for i in range(0, len(X_ext), 64):
        xb = torch.from_numpy(X_ext[i:i + 64]).permute(0, 3, 1, 2).float().div(255)
        xb = F.interpolate(xb, size=(IMG, IMG), mode="bilinear", antialias=True, align_corners=False)
        out.append(F.softmax(model(((xb - M_) / S_).to(DEVICE)).float(), 1).cpu())
    return torch.cat(out).numpy()


names = os.environ.get("TEA_COMP_MODELS", ",".join(COMPETITORS)).split(",")
summary_file = C / "summary.json"
summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
for name in names:
    for seed in SEEDS:
        key = f"{name}_seed{seed}"
        if (C / f"probs_{key}.npz").exists() and (C / f"ext_probs_{key}.npy").exists():
            continue
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model, backbone, head = build(name, 7)
        model.to(DEVICE)
        opt = torch.optim.AdamW([{"params": backbone, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=2)
        best, state, bad, hist, t0 = math.inf, None, 0, [], time.time()
        for ep in range(1, EPOCHS + 1):
            t = time.time()
            tl, ta = run_epoch(model, loader("train", seed), opt)
            vl, va = run_epoch(model, loader("val"))
            sched.step(vl)
            hist.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
            print(f"{LABELS[name]} seed {seed} epoch {ep:02d} train {ta:.3f} val {va:.3f} loss {vl:.3f} {time.time() - t:.0f}s", flush=True)
            if vl < best - 1e-4:
                best, bad = vl, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        model.load_state_dict(state)
        minutes = (time.time() - t0) / 60
        torch.save(state, C / f"{key}.pt")
        pd.DataFrame(hist).to_csv(C / f"history_{key}.csv", index=False)
        np.savez(C / f"probs_{key}.npz", val=predict(model, "val"), test=predict(model, "test"))
        np.save(C / f"ext_probs_{key}.npy", predict_ext(model))
        summary[key] = {"model": LABELS[name], "seed": seed, "train_minutes": minutes, "epochs_run": len(hist),
                        "parameters": sum(p.numel() for p in model.parameters())}
        summary_file.write_text(json.dumps(summary, indent=1))
        print(f"done {key} in {minutes:.1f} min", flush=True)
        del model
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
