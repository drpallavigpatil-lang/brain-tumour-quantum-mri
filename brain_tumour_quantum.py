"""
Hybrid quantum-classical brain tumour MRI classification
========================================================
Compares four classifier heads on the same frozen image features:

  quantum     6-qubit variational circuit with entanglement (36 circuit parameters)
  no_entangle the same circuit without CNOT gates           (36 circuit parameters)
  classical   a size-matched classical layer                (36 parameters)
  linear      a plain linear classifier on all image features

DATA  Download "brain tumor dataset" by Jun Cheng from figshare
      (doi.org/10.6084/m9.figshare.1512427) and unzip every .mat file into one folder.

SETUP pip install torch torchvision pennylane scikit-learn h5py pandas matplotlib

RUN   python brain_tumour_quantum.py --data path/to/mat_folder
      (Google Colab works. Start with --seeds 1 --epochs 10 to check that it runs.)

      Sensitivity analysis with two other feature extractors:
      python brain_tumour_quantum.py --data path/to/mat_folder --backbone densenet121 --out results_densenet
      python brain_tumour_quantum.py --data path/to/mat_folder --backbone efficientnet_b0 --out results_efficientnet

OUTPUT (folder "results")
      table1_dataset.csv, table2_image_level.csv, table3_patient_level.csv,
      table4_differences.csv, table5_noise.csv, predictions.csv,
      fig_risk_coverage.png, fig_confusion_quantum.png
"""
import argparse
import math
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.models import get_model

CLASSES = ["meningioma", "glioma", "pituitary"]  # dataset labels 1, 2, 3
N_QUBITS, N_LAYERS = 6, 2
HEADS = ["quantum", "no_entangle", "classical", "linear"]


# ------------------------------------------------------------------ data
def load_dataset(folder):
    files = sorted(Path(folder).rglob("*.mat"))
    images, labels, patients = [], [], []
    for f in files:
        with h5py.File(f, "r") as h:
            if "cjdata" not in h:          # skips cvind.mat
                continue
            d = h["cjdata"]
            img = np.array(d["image"], dtype=np.float32).T
            lo, hi = np.percentile(img, [1, 99])
            img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
            t = torch.from_numpy(img)[None, None]
            t = F.interpolate(t, size=(224, 224), mode="bilinear",
                              align_corners=False, antialias=True)[0, 0]
            images.append(t.half())
            labels.append(int(np.array(d["label"]).squeeze()) - 1)
            patients.append("".join(chr(int(c)) for c in np.array(d["PID"]).ravel()))
    if not images:
        raise SystemExit(f"No dataset .mat files found in {folder}")
    return torch.stack(images), np.array(labels), np.array(patients)


def extract_features(images, device, backbone="resnet18", pretrained=True):
    net = get_model(backbone, weights="IMAGENET1K_V1" if pretrained else None)
    if backbone == "resnet18":
        net.fc = nn.Identity()             # 512 features
    else:
        net.classifier = nn.Identity()     # 1024 (DenseNet-121) or 1280 (EfficientNet-B0)
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 64):
            x = images[i:i + 64].float().to(device)[:, None].repeat(1, 3, 1, 1)
            out.append(net((x - mean) / std).cpu())
    return torch.cat(out)


# ---------------------------------------------------------------- models
def make_circuit(entangle, noise_p=0.0):
    dev = qml.device("default.mixed" if noise_p > 0 else "default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        for w in range(N_QUBITS):
            qml.RY(inputs[:, w], wires=w)
        for layer in range(N_LAYERS):
            for w in range(N_QUBITS):
                qml.Rot(*weights[layer, w], wires=w)
            if entangle:
                for w in range(N_QUBITS):
                    qml.CNOT(wires=[w, (w + 1) % N_QUBITS])
            if noise_p > 0:
                for w in range(N_QUBITS):
                    qml.DepolarizingChannel(noise_p, wires=w)
        return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]

    return circuit


class Head(nn.Module):
    def __init__(self, kind, n_in=512):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.out = nn.Linear(n_in, len(CLASSES))
            return
        self.reduce = nn.Linear(n_in, N_QUBITS)
        self.out = nn.Linear(N_QUBITS, len(CLASSES))
        if kind == "classical":
            self.middle = nn.Linear(N_QUBITS, N_QUBITS, bias=False)   # 36 parameters
        else:
            self.weights = nn.Parameter(0.1 * torch.randn(N_LAYERS, N_QUBITS, 3))  # 36
            self.circuit = make_circuit(kind == "quantum")

    def set_noise(self, p):
        self.circuit = make_circuit(self.kind == "quantum", p)

    def forward(self, x):
        if self.kind == "linear":
            return self.out(x)
        z = torch.tanh(self.reduce(x))
        if self.kind == "classical":
            z = torch.tanh(self.middle(z))
        else:
            z = torch.stack(self.circuit(z * math.pi / 2, self.weights), dim=1).float()
        return self.out(z)


def train_head(kind, Xtr, ytr, Xva, yva, seed, epochs, patience=8):
    torch.manual_seed(seed)
    model = Head(kind, Xtr.shape[1])
    counts = torch.bincount(ytr, minlength=len(CLASSES)).float()
    cw = counts.sum() / (len(CLASSES) * counts)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(32):
            opt.zero_grad()
            F.cross_entropy(model(Xtr[idx]), ytr[idx], weight=cw).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = F.cross_entropy(model(Xva), yva, weight=cw).item()
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def fit_temperature(logits, y):
    """One temperature per model, fitted on validation patients (T between 0.05 and 20)."""
    logits = logits.double()
    r = minimize_scalar(lambda t: F.cross_entropy(logits / math.exp(t), y).item(),
                        bounds=(-3, 3), method="bounded")
    return math.exp(r.x)


# --------------------------------------------------------------- metrics
def ece(p, y, bins=15):
    conf, ok = p.max(1), p.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(ok[which == b].mean() - conf[which == b].mean()) * (which == b).mean()
               for b in range(bins) if (which == b).any())


def risk_coverage(p, y):
    order = np.argsort(-p.max(1), kind="stable")
    wrong = (p.argmax(1) != y)[order]
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(wrong) / n


def metrics(p, y):
    pred = p.argmax(1)
    cov, risk = risk_coverage(p, y)
    k = max(int(round(0.8 * len(y))) - 1, 0)
    return {
        "accuracy": (pred == y).mean(),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "macro_auc": roc_auc_score(y, p, multi_class="ovr", average="macro"),
        "ece": ece(p, y),
        "brier": ((p - np.eye(len(CLASSES))[y]) ** 2).sum(1).mean(),
        "aurc": risk.mean(),
        "error_at_80pct_coverage": risk[k],
    }


def to_patients(p, y, pid):
    """Mean probability over all slices of each patient."""
    ids = np.unique(pid)
    P = np.stack([p[pid == i].mean(0) for i in ids])
    Y = np.array([np.bincount(y[pid == i]).argmax() for i in ids])
    return P, Y, ids


def bootstrap_difference(pa, pb, y, pid, n_boot, rng):
    """Head A minus head B at patient level, resampling whole patients."""
    A, Y, _ = to_patients(pa, y, pid)
    B, _, _ = to_patients(pb, y, pid)
    keys = ["balanced_accuracy", "macro_f1", "ece", "brier", "aurc"]
    point = {k: metrics(A, Y)[k] - metrics(B, Y)[k] for k in keys}
    strata = [np.where(Y == c)[0] for c in range(len(CLASSES))]
    boots = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(s, len(s)) for s in strata])
        ma, mb = metrics(A[i], Y[i]), metrics(B[i], Y[i])
        boots.append([ma[k] - mb[k] for k in keys])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return [{"metric": k, "difference": point[k], "ci_low": lo[j], "ci_high": hi[j]}
            for j, k in enumerate(keys)]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--backbone", default="resnet18",
                    choices=["resnet18", "densenet121", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--noise", type=float, nargs="*", default=[0.001, 0.01, 0.05])
    ap.add_argument("--no-pretrained", action="store_true", help="software test only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading images ...")
    images, y, pid = load_dataset(a.data)
    pd.DataFrame([{"class": c, "patients": len(np.unique(pid[y == i])),
                   "images": int((y == i).sum())} for i, c in enumerate(CLASSES)]
                 ).to_csv(out / "table1_dataset.csv", index=False)
    print(f"{len(y)} images, {len(np.unique(pid))} patients. Extracting features ...")
    X = extract_features(images, device, a.backbone, not a.no_pretrained)
    yt = torch.from_numpy(y).long()

    probs = {(h, s): np.zeros((len(y), len(CLASSES))) for h in HEADS for s in range(a.seeds)}
    noisy = {(h, p, s): np.zeros((len(y), len(CLASSES)))
             for h in ["quantum", "no_entangle"] for p in a.noise for s in range(a.seeds)}

    # Patients never cross between training, validation and test sets.
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for fold, (dev_i, te) in enumerate(outer.split(X, y, pid)):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=100 + fold)
        tr, va = next(inner.split(X[dev_i], y[dev_i], pid[dev_i]))
        tr, va = dev_i[tr], dev_i[va]
        assert not (set(pid[tr]) & set(pid[te]) or set(pid[va]) & set(pid[te])
                    or set(pid[tr]) & set(pid[va])), "patient leakage"
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6       # training patients only
        Z = (X - mu) / sd
        for s in range(a.seeds):
            for h in HEADS:
                m = train_head(h, Z[tr], yt[tr], Z[va], yt[va], s, a.epochs)
                with torch.no_grad():
                    T = fit_temperature(m(Z[va]).detach(), yt[va])
                    probs[h, s][te] = F.softmax(m(Z[te]) / T, 1).numpy()
                    if h in ("quantum", "no_entangle"):
                        for p in a.noise:                 # noise at test time only
                            m.set_noise(p)
                            noisy[h, p, s][te] = np.concatenate(
                                [F.softmax(m(b) / T, 1).numpy() for b in Z[te].split(64)])
            print(f"fold {fold + 1}/5  seed {s + 1}/{a.seeds} done", flush=True)

    # ---- tables: metrics per seed, then mean and SD over seeds
    def summarise(level):
        rows = []
        for h in HEADS:
            per_seed = []
            for s in range(a.seeds):
                p, t = probs[h, s], y
                if level == "patient":
                    p, t, _ = to_patients(p, y, pid)
                per_seed.append(metrics(p, t))
            d = pd.DataFrame(per_seed)
            row = {"head": h}
            for c in d:
                row[c], row[c + "_sd"] = d[c].mean(), d[c].std(ddof=1) if a.seeds > 1 else 0.0
            rows.append(row)
        return pd.DataFrame(rows)

    t2, t3 = summarise("image"), summarise("patient")
    t2.round(4).to_csv(out / "table2_image_level.csv", index=False)
    t3.round(4).to_csv(out / "table3_patient_level.csv", index=False)

    mean_p = {h: np.mean([probs[h, s] for s in range(a.seeds)], 0) for h in HEADS}
    rng = np.random.default_rng(0)
    rows = []
    for other in ["classical", "no_entangle", "linear"]:
        for r in bootstrap_difference(mean_p["quantum"], mean_p[other], y, pid, a.boot, rng):
            rows.append({"comparison": f"quantum - {other}", **r})
    t4 = pd.DataFrame(rows)
    t4.round(4).to_csv(out / "table4_differences.csv", index=False)

    rows = []
    for h in ["quantum", "no_entangle"]:
        for p in [0.0] + list(a.noise):
            ms = []
            for s in range(a.seeds):
                q = probs[h, s] if p == 0 else noisy[h, p, s]
                P, Y, _ = to_patients(q, y, pid)
                ms.append(metrics(P, Y))
            rows.append({"head": h, "depolarising_p": p, **pd.DataFrame(ms).mean().to_dict()})
    pd.DataFrame(rows).round(4).to_csv(out / "table5_noise.csv", index=False)

    pred = pd.DataFrame({"patient": pid, "label": y})
    for h in HEADS:
        for c, name in enumerate(CLASSES):
            pred[f"{h}_{name}"] = mean_p[h][:, c]
    pred.to_csv(out / "predictions.csv", index=False)

    # ---- figures (patient level, probabilities averaged over seeds)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for h, style in zip(HEADS, ["-", "--", "-.", ":"]):
        P, Y, _ = to_patients(mean_p[h], y, pid)
        cov, risk = risk_coverage(P, Y)
        ax.plot(100 * cov, 100 * risk, style, label=h.replace("_", " "))
    ax.set(xlabel="Patients classified automatically (%)", ylabel="Error among them (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_risk_coverage.png", dpi=300)

    P, Y, _ = to_patients(mean_p["quantum"], y, pid)
    cm = confusion_matrix(Y, P.argmax(1), labels=range(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=20)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(out / "fig_confusion_quantum.png", dpi=300)

    print("\nPatient-level results\n", t3.round(3).to_string(index=False))
    print("\nQuantum minus other heads (95% CI)\n", t4.round(3).to_string(index=False))
    print(f"\nAll tables and figures saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
