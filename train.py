"""Stratified K-fold training and comprehensive evaluation for this model.

标准 PyTorch 参考训练脚本：读取 ImageFolder 格式数据集（<data-dir>/<class>/*.png|jpg），
执行分层 K 折交叉验证，不做简单留出划分，也不使用测试折早停选模。

Reference PyTorch trainer. Expected data layout:
    <data-dir>/<class_0>/*.png|jpg
    <data-dir>/<class_1>/...
It runs stratified K-fold cross-validation (no simple hold-out split and no
early stopping on the outer fold) and reports comprehensive metrics.

Example:
    python train.py --data-dir /path/to/NEU-CLS --kfold 5 --epochs 30 --batch 64
"""
import argparse
import contextlib
import io
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import MODEL_NAME, build_model

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=10.0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, test_tf


def ece_score(y_true, prob, n_bins=15):
    conf = prob.max(1)
    pred = prob.argmax(1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() > 0:
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(y_true, prob, classes):
    """Accuracy, balanced accuracy, macro/weighted scores, kappa, MCC, AUC, AP, NLL, Brier, ECE."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=np.float64)
    C = len(classes)
    y_pred = prob.argmax(1)
    n = len(y_true)
    present = np.unique(y_true)
    labels = list(range(C)) if len(present) == C else list(present)
    out = {"n": int(n), "acc": float(accuracy_score(y_true, y_pred)),
           "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
           "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
           "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
           "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
           "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
           "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
           "mcc": float(matthews_corrcoef(y_true, y_pred))}
    try:
        out["auc_macro_ovr"] = float(roc_auc_score(y_true, prob[:, labels], multi_class="ovr", average="macro", labels=labels))
        out["auc_weighted_ovr"] = float(roc_auc_score(y_true, prob[:, labels], multi_class="ovr", average="weighted", labels=labels))
    except Exception:
        out["auc_macro_ovr"] = float("nan")
        out["auc_weighted_ovr"] = float("nan")
    onehot = np.eye(C)[y_true]
    try:
        out["ap_macro_ovr"] = float(average_precision_score(onehot[:, labels], prob[:, labels], average="macro"))
    except Exception:
        out["ap_macro_ovr"] = float("nan")
    p_true = np.clip(prob[np.arange(n), y_true], 1e-12, 1.0)
    out["nll"] = float(-np.mean(np.log(p_true)))
    out["brier"] = float(np.mean(np.sum((prob - onehot) ** 2, axis=1)))
    out["ece"] = ece_score(y_true, prob)
    per = {}
    for c in range(C):
        yc = (y_true == c).astype(int)
        pc = (y_pred == c).astype(int)
        tp = int(((pc == 1) & (yc == 1)).sum())
        fp = int(((pc == 1) & (yc == 0)).sum())
        fn = int(((pc == 0) & (yc == 1)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        try:
            auc = float(roc_auc_score(yc, prob[:, c])) if 0 < yc.sum() < len(yc) else float("nan")
        except Exception:
            auc = float("nan")
        per[classes[c]] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4),
                           "auc": None if math.isnan(auc) else round(auc, 4), "support": int(yc.sum())}
    out["per_class"] = per
    out["confusion"] = confusion_matrix(y_true, y_pred, labels=list(range(C))).tolist()
    return out


def model_stats(model, device):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    n_param = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    gflops = fc.get_total_flops() / 1e9
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    st = {"params_M": round(n_param / 1e6, 3), "n_params": int(n_param),
          "gflops_fp32": round(gflops, 3), "model_size_mb": round(len(buf.getvalue()) / 1024 ** 2, 2)}
    if device.type == "cuda":
        xb = torch.randn(32, 3, 224, 224, device=device)
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        t1 = []
        for _ in range(200):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            t1.append((time.perf_counter() - t0) * 1000)
        for _ in range(10):
            model(xb)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            model(xb)
        torch.cuda.synchronize()
        tb = time.perf_counter() - t0
        st.update({"latency_ms_p50": round(float(np.median(t1)), 2),
                   "latency_ms_p95": round(float(np.percentile(t1, 95)), 2),
                   "throughput_b32_ips": round(float(50 * 32 / tb), 1)})
    return st


@torch.no_grad()
def predict_probs(model, loader, device, tta=False):
    model.eval()
    outs = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        views = [xb, xb.flip(-1), xb.flip(-2), xb.flip(-1).flip(-2)] if tta else [xb]
        ps = []
        for z in views:
            ctx = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()
            with ctx:
                logits = model(z)
            ps.append(torch.softmax(logits.float(), dim=1))
        outs.append((torch.stack(ps, 0).mean(0) if tta else ps[0]).cpu())
    return torch.cat(outs, 0).numpy()


def train_one_fold(model, train_loader, test_loader, args, device, classes, fold, test_targets):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    E, warmup = args.epochs, args.warmup

    def lr_factor(ep):
        if warmup > 0 and ep <= warmup:
            return ep / warmup
        t = (ep - warmup) / max(E - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))

    hist, ep_times = [], []
    t_all = time.perf_counter()
    for ep in range(1, E + 1):
        lr_now = args.lr * lr_factor(ep)
        for g in opt.param_groups:
            g["lr"] = lr_now
        model.train()
        t0 = time.perf_counter()
        run_loss, nb, run_ok, n_seen = 0.0, 0, 0, 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if len(xb) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with ctx:
                logits = model(xb)
                loss = crit(logits, yb)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            run_loss += float(loss.item())
            nb += 1
            run_ok += int((logits.detach().argmax(1) == yb).sum().item())
            n_seen += len(yb)
        ep_t = time.perf_counter() - t0
        ep_times.append(ep_t)
        hist.append({"epoch": ep, "loss": round(run_loss / max(nb, 1), 4),
                     "train_acc": round(run_ok / max(n_seen, 1), 4), "lr": float(lr_now), "time_s": round(ep_t, 2)})
        if ep == 1 or ep == E:
            print(f"[{MODEL_NAME} f{fold}] ep{ep:02d}/{E} loss={run_loss / max(nb, 1):.4f} "
                  f"train_acc={run_ok / max(n_seen, 1):.4f} t={ep_t:.2f}s", flush=True)
    train_time = time.perf_counter() - t_all

    prob = predict_probs(model, test_loader, device, tta=False)
    m = compute_metrics(test_targets, prob, classes)
    m_tta = None
    prob_tta = None
    if not args.no_tta:
        prob_tta = predict_probs(model, test_loader, device, tta=True)
        m_tta = compute_metrics(test_targets, prob_tta, classes)
    peak_mem = torch.cuda.max_memory_allocated() / 1024 ** 3 if use_amp else 0.0
    return {"fold": fold, "n_train": len(train_loader.dataset), "n_test": len(test_targets),
            "train_time_s": round(train_time, 2),
            "epoch_time_median_s": round(float(np.median(ep_times)), 3),
            "peak_train_mem_gb": round(float(peak_mem), 2),
            "history": hist, "test": m, "test_tta": m_tta}, prob, prob_tta


def main():
    ap = argparse.ArgumentParser(description=f"Stratified K-fold trainer for {MODEL_NAME}")
    ap.add_argument("--data-dir", required=True, help="ImageFolder root: <data-dir>/<class>/*.png|jpg")
    ap.add_argument("--kfold", type=int, default=5)
    ap.add_argument("--fold", default="all", help="'all' or comma-separated fold indices, e.g. 0,1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--drop-path", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    seed_all(args.seed)
    train_tf, test_tf = make_transforms()
    # Two ImageFolder handles share the same file list/targets, with different transforms.
    ds_train_tf = datasets.ImageFolder(args.data_dir, transform=train_tf)
    ds_test_tf = datasets.ImageFolder(args.data_dir, transform=test_tf)
    classes = ds_train_tf.classes
    nc = len(classes)
    targets = np.asarray(ds_train_tf.targets)
    N = len(targets)
    print(f"[{MODEL_NAME}] data={args.data_dir} N={N} classes={nc} device={device}", flush=True)

    out_name = args.name or f"{MODEL_NAME.lower()}_neu_cls_k{args.kfold}_s{args.seed}"
    out_dir = args.out_dir or os.path.join("runs", out_name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)

    model_probe = build_model(nc, dropout=args.dropout, drop_path=args.drop_path).to(device)
    stats = model_stats(model_probe, device)
    print(f"[{MODEL_NAME}] model_stats: {stats}", flush=True)
    del model_probe

    skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
    splits = list(skf.split(np.zeros(N), targets))
    folds_to_run = list(range(args.kfold)) if args.fold == "all" else [int(v) for v in args.fold.split(",")]

    pin = device.type == "cuda"
    fold_results, oof_prob_parts, oof_y_parts, oof_tta_parts = [], [], [], []
    for fold, (tr_idx, te_idx) in enumerate(splits):
        if fold not in folds_to_run:
            continue
        seed_all(args.seed * 1000 + fold)
        train_ds = Subset(ds_train_tf, tr_idx.tolist())
        test_ds = Subset(ds_test_tf, te_idx.tolist())
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                  pin_memory=pin, drop_last=False)
        test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=args.workers, pin_memory=pin)
        model = build_model(nc, dropout=args.dropout, drop_path=args.drop_path).to(device)
        print(f"[{MODEL_NAME}] ===== fold {fold}: train={len(train_ds)} test={len(test_ds)} =====", flush=True)
        r, prob, prob_tta = train_one_fold(model, train_loader, test_loader, args, device, classes, fold, targets[te_idx])
        r["te_idx"] = te_idx.tolist()
        ckpt_path = os.path.join(out_dir, "checkpoints", f"fold{fold}.pt")
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "classes": classes, "model": MODEL_NAME, "fold": fold,
                    "acc": r["test"]["acc"], "args": vars(args)}, ckpt_path)
        r["checkpoint"] = os.path.relpath(ckpt_path, out_dir)
        print(f"[{MODEL_NAME}] fold {fold}: acc={r['test']['acc']:.4f} f1={r['test']['f1_macro']:.4f} "
              f"auc={r['test']['auc_macro_ovr']:.4f} train={r['train_time_s']:.1f}s"
              + (f" tta={r['test_tta']['acc']:.4f}" if r["test_tta"] else ""), flush=True)
        fold_results.append(r)
        oof_prob_parts.append(prob)
        oof_y_parts.append(targets[te_idx])
        if prob_tta is not None:
            oof_tta_parts.append(prob_tta)

    scalar_keys = ["acc", "balanced_acc", "f1_macro", "f1_weighted", "precision_macro", "recall_macro",
                   "kappa", "mcc", "auc_macro_ovr", "auc_weighted_ovr", "ap_macro_ovr", "nll", "brier", "ece"]
    summary = {}
    if len(fold_results) > 1:
        for k in scalar_keys:
            vals = np.array([f["test"][k] for f in fold_results], dtype=float)
            summary[k] = {"mean": round(float(np.nanmean(vals)), 5),
                          "std": round(float(np.nanstd(vals, ddof=1)), 5),
                          "min": round(float(np.nanmin(vals)), 5), "max": round(float(np.nanmax(vals)), 5)}
        if all(f["test_tta"] for f in fold_results):
            for k in ("acc", "f1_macro", "auc_macro_ovr"):
                vals = np.array([f["test_tta"][k] for f in fold_results], dtype=float)
                summary[k + "_tta"] = {"mean": round(float(np.nanmean(vals)), 5),
                                       "std": round(float(np.nanstd(vals, ddof=1)), 5)}
    oof_y = np.concatenate(oof_y_parts)
    oof = compute_metrics(oof_y, np.concatenate(oof_prob_parts), classes)
    oof_tta = (compute_metrics(oof_y, np.concatenate(oof_tta_parts), classes)
               if len(oof_tta_parts) == len(fold_results) else None)
    result = {"name": out_name, "model": MODEL_NAME, "dataset": os.path.abspath(args.data_dir),
              "kfold": args.kfold, "seed": args.seed, "folds_run": folds_to_run, "epochs": args.epochs,
              "batch": args.batch, "lr": args.lr, "wd": args.wd, "label_smoothing": args.label_smoothing,
              "warmup": args.warmup, "dropout": args.dropout, "drop_path": args.drop_path,
              "input": "224x224 RGB", "classes": classes, "n_total": int(N), "model_stats": stats,
              "summary": summary, "oof": oof, "oof_tta": oof_tta, "folds": fold_results,
              "total_time_s": round(float(sum(r["train_time_s"] for r in fold_results)), 1)}
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    acc_txt = (f" | {args.kfold}-fold acc={summary['acc']['mean']:.4f}±{summary['acc']['std']:.4f}"
               if "acc" in summary else "")
    print(f"[{MODEL_NAME}] DONE OOF acc={oof['acc']:.4f} f1={oof['f1_macro']:.4f}{acc_txt} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()