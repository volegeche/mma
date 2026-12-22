"""Run matched FER2013 experiments, or rebuild their comparison from saved scores."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from build_densenet import main as train
from fer2013 import ALL_CLASSES, PAPER_CLASSES, VALENCE_CLASSES, aggregate_valence, map_samples
from fer_report import metrics, plot_comparison, save_test, write_json


TASKS = {
    "seven": (ALL_CLASSES, ["--classes", "7"]),
    "paper": (PAPER_CLASSES, ["--shared-split"]),
    "valence": (VALENCE_CLASSES, ["--valence"]),
}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_splits(folder, classes):
    parts = {"train": [], "val": [], "test": []}
    for row in read_rows(folder / "splits.csv"):
        parts[row["split"]].append((Path(row["path"]), classes.index(row["class"])))
    return parts


def load_predictions(folder, classes, samples):
    rows = read_rows(folder / "predictions.csv")
    actual = [(Path(r["path"]), classes.index(r["true"])) for r in rows]
    if actual != samples:
        raise ValueError(f"{folder} 的测试路径、顺序或标签与基准清单不符")
    p = np.array([[r[f"p_{c}"] for c in classes] for r in rows], dtype=np.float32)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError(f"{folder} 的预测概率无效")
    return p


def labels(samples):
    return np.array([i for _, i in samples])


def paired_counts(y, direct, derived):
    """在相同样本上比较两个决策，避免用不同任务的分数相减。"""
    a = direct.argmax(1) == y
    b = derived.argmax(1) == y
    return {"direct_only": int((a & ~b).sum()), "derived_only": int((~a & b).sum()),
            "both_correct": int((a & b).sum()), "both_wrong": int((~a & ~b).sum()),
            "accuracy_delta_pp": float((a.mean() - b.mean()) * 100)}


def summarize(out):
    """Verify shared splits and training settings before computing test contrasts."""
    base = read_splits(out / "seven", ALL_CLASSES)
    scores, validation, predictions = {}, {}, {}
    settings = None
    for task, (classes, _) in TASKS.items():
        folder = out / task
        config = json.loads((folder / "config.json").read_text())
        if tuple(config["classes"]) != classes:
            raise ValueError(f"{task} 的类别顺序不符")
        params = {k: config[k] for k in ("seed", "per_class", "epochs", "freeze_epochs",
                                          "lr", "batch_size", "patience", "pretrained")}
        if settings is None:
            settings = params
        if settings != params:
            raise ValueError(f"{task} 的训练配置与七分类不匹配")
        splits = read_splits(folder, classes)
        for part in base:
            if splits[part] != map_samples(base[part], classes):
                raise ValueError(f"{task} 的 {part} 清单与七分类不匹配")
        epochs = read_rows(folder / "history.csv")
        best = min(epochs, key=lambda x: float(x["val_loss"]))
        if int(best["epoch"]) != config["best_epoch"]:
            raise ValueError(f"{task} 的模型轮次不符合验证损失最小原则")
        validation[task] = {
            "train_n": len(splits["train"]), "val_n": len(splits["val"]),
            "epoch": config["best_epoch"],
            **{k: float(best["val_" + k]) for k in ("loss", "accuracy", "macro_f1", "macro_auc")},
        }
        test = splits["test"]
        predictions[task] = load_predictions(folder, classes, test)
        scores[task] = {"n": len(test), **metrics(labels(test), predictions[task])}

    paper = map_samples(base["test"], PAPER_CLASSES)
    restricted = load_predictions(out / "seven/restricted_3", PAPER_CLASSES, paper)
    scores["seven_restricted"] = {"n": len(paper), **metrics(labels(paper), restricted)}
    comparisons = {"paper": paired_counts(labels(paper), predictions["paper"], restricted)}
    for surprise in ("neutral", "positive"):
        task = f"seven_valence_{surprise}"
        test = map_samples(base["test"], VALENCE_CLASSES, surprise)
        probs = aggregate_valence(predictions["seven"], surprise)
        y = labels(test)
        scores[task] = {"n": len(y), **metrics(y, probs)}
        folder = out / task
        folder.mkdir(exist_ok=True)
        print(f"Valence via summed probabilities, surprise -> {surprise}")
        save_test(folder, Path("."), VALENCE_CLASSES, test, y, probs)
        if surprise == "neutral":
            comparisons["valence"] = paired_counts(y, predictions["valence"], probs)

    summary = {"settings": settings, "validation": validation, "test": scores, "paired": comparisons}
    write_json(out / "comparison.json", summary)
    plot_comparison(out, scores)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "test_n", "test_accuracy", "test_macro_f1", "test_macro_auc"])
        for name, row in scores.items():
            writer.writerow([name, row["n"], row["accuracy"], row["macro_f1"], row["macro_auc"]])
            print(f"{name:25} n={row['n']:5}  Accuracy={row['accuracy']:.4f}  "
                  f"Macro-F1={row['macro_f1']:.4f}  Macro-AUC={row['macro_auc']:.4f}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="新的实验目录")
    parser.add_argument("--summarize", type=Path, help="从已有的三组输出重新计算对照结果，无需训练")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)
    if args.summarize:
        if args.output:
            parser.error("--summarize 直接更新原目录，无需指定 --output")
        return summarize(args.summarize)
    out = args.output or Path("runs") / f"compare_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    common = ["--epochs", str(args.epochs), "--seed", str(args.seed),
              "--per-class", str(args.per_class), "--batch-size", str(args.batch_size)]
    if args.device:
        common += ["--device", args.device]
    if args.data_dir:
        common += ["--data-dir", str(args.data_dir)]
    if args.no_pretrained:
        common += ["--no-pretrained"]
    for name, (_, options) in TASKS.items():
        train([*common, *options, "--output", str(out / name)])
    return summarize(out)


if __name__ == "__main__":
    main()
