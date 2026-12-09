"""Checks for the competitor models (E20) and the Grad-CAM analysis (E19), from the saved outputs."""
import ast
import json

import numpy as np
import pandas as pd
import pytest
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torchvision import models

import fusionlib as fl
from conftest import MODELS, OUT, SEEDS

C, R, A = OUT.parent / "outputs_competitors", OUT / "revision", OUT / "analysis"
COMP = ["mobilenet_v3_large", "efficientnet_b0", "convnext_tiny", "swin_t", "vit_b_16"]
LABEL = {"mobilenet_v3_large": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T",
         "swin_t": "Swin-T", "vit_b_16": "ViT-B/16"}
BASE = {"cnn": "CNN", "densenet121": "DenseNet121", "vgg16": "VGG16"}
Y_EXT = np.load(A / "external_labels.npy")


def heads():
    """Classifier paths from competitors.py, read without running the script (it trains on import)."""
    tree = ast.parse((OUT.parent / "competitors.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "COMPETITORS":
            return {k.value: v.elts[2].value for k, v in zip(node.value.keys, node.value.values)}


def comp_probs(name, s):
    z = np.load(C / f"probs_{name}_seed{s}.npz")
    return z["val"], z["test"], np.load(C / f"ext_probs_{name}_seed{s}.npy")


@pytest.fixture(scope="module")
def all_seeds():
    return pd.read_csv(R / "e20_competitors_all_seeds.csv")


def test_head_paths_point_at_the_classifier():
    h = heads()
    assert set(h) == set(COMP)
    for name, path in h.items():
        m = getattr(models, name)(weights=None)
        for part in path.split("."):
            m = m[int(part)] if part.isdigit() else getattr(m, part)
        assert isinstance(m, nn.Linear) and m.out_features == 1000, name


@pytest.mark.parametrize("name", COMP)
def test_saved_predictions(name, labels):
    for s in SEEDS:
        val, test, ext = comp_probs(name, s)
        assert val.shape == (len(labels["val"]), 7) and test.shape == (len(labels["test"]), 7) and ext.shape == (len(Y_EXT), 7)
        for p in (val, test, ext):
            assert np.all(p >= 0) and np.allclose(p.sum(1), 1, atol=1e-4)


def test_summary_has_every_run():
    summ = json.loads((C / "summary.json").read_text())
    assert set(summ) == {f"{n}_seed{s}" for n in COMP for s in SEEDS}
    for k, v in summ.items():
        assert v["model"] == LABEL[k.rsplit("_seed", 1)[0]] and 1 <= v["epochs_run"] <= 25


@pytest.mark.parametrize("name", COMP)
def test_accuracy_matches_table(name, labels, all_seeds):
    rows = all_seeds[all_seeds.model == LABEL[name]].set_index("seed")
    for s in SEEDS:
        _, test, ext = comp_probs(name, s)
        assert accuracy_score(labels["test"], test.argmax(1)) * 100 == pytest.approx(rows.loc[s, "acc"])
        assert accuracy_score(Y_EXT, ext.argmax(1)) * 100 == pytest.approx(rows.loc[s, "ext_acc"])


def test_summary_table_is_mean_and_sd(all_seeds):
    tab = pd.read_csv(R / "e20_competitors.csv").set_index("model")
    for model, g in all_seeds.groupby("model"):
        for col in ("acc", "ext_acc", "ext_wrong_advice"):
            mean, sd = (float(x) for x in tab.loc[model, col].split(" ± "))
            assert g[col].mean() == pytest.approx(mean, abs=0.006) and g[col].std() == pytest.approx(sd, abs=0.006)


def test_numbers_quoted_in_paper():
    tab = pd.read_csv(R / "e20_competitors.csv").set_index("model")
    assert tab.loc["ConvNeXt-T", "acc"] == "95.14 ± 0.24"
    assert tab.loc["Swin-T", "ext_acc"] == "58.88 ± 1.18"
    assert tab.loc["CNN + DenseNet121 + VGG16", "ext_wrong_advice"] == "19.81 ± 0.87"
    drop = {m: float(tab.loc[m, "acc"].split()[0]) - float(tab.loc[m, "ext_acc"].split()[0]) for m in tab.index}
    assert min(drop.values()) > 35


def test_mcnemar_matches_csv(probs, labels):
    mc = pd.read_csv(R / "e20_mcnemar.csv").set_index("competitor")
    for name in COMP:
        p = []
        for s in SEEDS:
            w = fl.accuracy_weights([probs[s, m]["val"] for m in MODELS], labels["val"])
            triple = fl.weighted_average([probs[s, m]["test"] for m in MODELS], w)
            p.append(fl.mcnemar(triple.argmax(1) == labels["test"], comp_probs(name, s)[1].argmax(1) == labels["test"])[2])
        assert " / ".join(f"{x:.3f}" for x in p) == mc.loc[LABEL[name], "p_in"]


# ---------------------------------------------------------------- Grad-CAM (E19)
@pytest.fixture(scope="module")
def cam():
    return pd.read_csv(R / "e19_gradcam.csv"), pd.read_csv(R / "e19_gradcam_summary.csv")


def test_cam_shares_are_valid(cam):
    df, _ = cam
    for c in ("leaf_share", "leaf_area", "near_share", "near_area"):
        assert df[c].between(0, 1 + 1e-6).all(), c
    assert (df.near_share >= df.leaf_share - 1e-6).all() and (df.near_area >= df.leaf_area).all()


def test_cam_summary_matches_rows(cam):
    df, summ = cam
    for (model, data), g in df.groupby(["model", "data"]):
        r = summ[(summ.model == model) & (summ.data == data)].iloc[0]
        assert r.n == len(g) and r.leaf_share == pytest.approx(g.leaf_share.mean(), abs=1e-4)
        assert r.accuracy == pytest.approx(g.correct.mean(), abs=1e-4) and r.ratio == pytest.approx(g.leaf_share.mean() / g.leaf_area.mean(), abs=1e-3)


def test_cam_predictions_match_saved_predictions(cam, probs, labels):
    """The Grad-CAM forward pass gives the same predictions as the saved seed-42 outputs."""
    _, summ = cam
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(Y_EXT == c), 200, replace=False) for c in sorted(set(Y_EXT.tolist()))]))
    for m, lab in BASE.items():
        r = summ.set_index(["model", "data"])
        test_acc = (probs[42, m]["test"].argmax(1) == labels["test"]).mean()
        ext_acc = (np.load(A / f"ext_probs_{m}_seed42.npy")[idx].argmax(1) == Y_EXT[idx]).mean()
        assert r.loc[(lab, "teaLeafBD"), "accuracy"] == pytest.approx(test_acc, abs=1e-3)
        assert r.loc[(lab, "TeaLeafDiseaseBD"), "accuracy"] == pytest.approx(ext_acc, abs=2e-3)
