"""FER2013 训练、验证和测试使用同一指标定义。"""

import csv
import json
from collections import Counter

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
    roc_auc_score, roc_curve,
)


def metrics(truth, probabilities):
    """按每个类别对其余类分别计算 ROC-AUC，再做等权平均。"""
    pred = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "macro_auc": float(roc_auc_score(truth, probabilities, multi_class="ovr", average="macro")),
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def save_splits(out, root, classes, splits):
    counts = {}
    with (out / "splits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "path", "class"])
        for split, samples in splits.items():
            counts[split] = Counter(classes[i] for _, i in samples)
            for path, label in samples:
                writer.writerow([split, path.relative_to(root), classes[label]])
    write_json(out / "counts.json", counts)
    fig = Figure(figsize=(4 * len(splits), 3.6), layout="constrained")
    axes = fig.subplots(1, len(splits), squeeze=False)[0]
    for ax, (split, count) in zip(axes, counts.items()):
        bars = ax.bar(classes, [count[name] for name in classes])
        ax.bar_label(bars)
        ax.margins(y=0.15)
        ax.set_title(f"{split} (n={sum(count.values())})")
        ax.tick_params(axis="x", rotation=35)
    fig.savefig(out / "distribution.png", dpi=150)


def save_history(out, rows):
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(10, 7), layout="constrained")
    for ax, key in zip(fig.subplots(2, 2).flat, ("loss", "accuracy", "macro_f1", "macro_auc")):
        for split in ("train", "val"):
            ax.plot([r["epoch"] for r in rows], [r[f"{split}_{key}"] for r in rows],
                    marker=".", label=split)
        ax.set(xlabel="Epoch", ylabel=key)
        ax.legend()
    fig.savefig(out / "curves.png", dpi=150)


def plot_comparison(out, scores):
    """只在同一批图片、同一组目标标签内比较两种决策。"""
    panels = [
        ("Paper expressions", "paper", "seven_restricted"),
        ("Derived valence labels", "valence", "seven_valence_neutral"),
    ]
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    axes = fig.subplots(1, 2)
    y = np.arange(3)
    for ax, (title, direct, derived) in zip(axes, panels):
        for name, offset, color, label in [
            (direct, -0.18, "#146C69", "Direct training"),
            (derived, 0.18, "#5065AD", "From seven outputs"),
        ]:
            values = [scores[name][k] for k in ("accuracy", "macro_f1", "macro_auc")]
            bars = ax.barh(y + offset, values, 0.31, color=color, label=label)
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_yticks(y, ["Accuracy", "Macro-F1", "Macro-AUC"])
        ax.set(xlim=(0, 1.14), xticks=np.linspace(0, 1, 6))
        ax.set_title(f"{title}  ·  {scores[direct]['n']:,} test images", pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E7EF")
        ax.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    fig.savefig(out / "comparison.png", dpi=160)


def save_test(out, root, classes, samples, truth, probabilities):
    pred = probabilities.argmax(axis=1)
    result = metrics(truth, probabilities)
    result["n"] = len(truth)
    result["report"] = classification_report(
        truth, pred, target_names=classes, output_dict=True, zero_division=0
    )
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "predicted", *[f"p_{name}" for name in classes]])
        for (path, label), guess, probs in zip(samples, pred, probabilities, strict=True):
            writer.writerow([path.relative_to(root), classes[label], classes[guess], *probs])

    fig = Figure(figsize=(7, 6), layout="constrained")
    display = ConfusionMatrixDisplay.from_predictions(
        truth, pred, display_labels=classes, values_format="d", cmap="Blues",
        xticks_rotation=35, ax=fig.subplots(),
    )
    result["confusion_matrix"] = display.confusion_matrix.tolist()
    result["classes"] = list(classes)
    fig.savefig(out / "confusion_matrix.png", dpi=150)

    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    for i, name in enumerate(classes):
        binary = np.asarray(truth) == i
        auc = float(roc_auc_score(binary, probabilities[:, i]))
        result["report"][name]["auc"] = auc
        fpr, tpr, _ = roc_curve(binary, probabilities[:, i])
        ax.plot(fpr, tpr, label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC (one vs rest)")
    ax.legend()
    fig.savefig(out / "roc.png", dpi=150)
    write_json(out / "test.json", result)
    print(f"Test n={len(truth)}  Accuracy={result['accuracy']:.4f}  "
          f"Macro-F1={result['macro_f1']:.4f}  Macro-AUC={result['macro_auc']:.4f}")
