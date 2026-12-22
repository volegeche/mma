"""FER2013 论文三分类（默认）、七分类与情绪倾向分类。"""

import argparse
import csv
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from fer2013 import (
    ALL_CLASSES, CLASS_SETS, PAPER_CLASSES, VALENCE_CLASSES, FaceDataset,
    map_samples, test_samples, training_splits,
)
from fer_report import metrics, save_history, save_splits, save_test, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--classes", type=int, choices=CLASS_SETS, help="默认 3，复评时从权重读取")
    task.add_argument("--valence", action="store_true", help="从七种表情派生倾向标签，训练独立三分类模型")
    task.add_argument("--shared-split", action="store_true", help="在七类统一去重及划分后只训练论文三类")
    parser.add_argument("--data-dir", type=Path, help="含 train 和 test 的 FER2013 目录，默认查找 data/fer2013")
    parser.add_argument("--output", type=Path, help="新建结果目录，默认 runs/任务名_时间")
    parser.add_argument("--evaluate", type=Path, help="仅复评本脚本保存的 best.pth")
    parser.add_argument("--prepare-only", action="store_true", help="只核对数据、生成划分清单和分布图")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="默认自动选择")
    parser.add_argument("--per-class", type=int, default=1000, help="每种原始表情的训练样本数，0 使用全部")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--freeze-epochs", type=int, default=1, help="仅训练分类头的轮数")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--trials", type=int, default=0, help="Optuna 仅以验证损失调参，默认关闭")
    parser.add_argument("--no-pretrained", action="store_true", help="离线检查用，随机初始化并训练全网")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.patience, args.lr) <= 0:
        parser.error("epochs、batch-size、patience 和 lr 必须为正数")
    if min(args.trials, args.per_class, args.freeze_epochs) < 0:
        parser.error("trials、per-class 和 freeze-epochs 不能为负")
    if sum([bool(args.evaluate), args.prepare_only, bool(args.trials)]) > 1:
        parser.error("复评、仅划分数据和调参不能同时启用")
    return args


def build_model(num_classes, pretrained):
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.classifier.in_features, num_classes))
    return model


def train_mode(model, epoch, freeze_epochs, pretrained):
    model.train()
    if pretrained:
        # 固定早期卷积层及其 BatchNorm 统计量，第二阶段只解冻最后一组特征层。
        model.features.requires_grad_(False).eval()
        if epoch > freeze_epochs:
            model.features.denseblock4.requires_grad_(True).train()
            model.features.norm5.requires_grad_(True).train()


def run_epoch(model, loader, device, criterion=None, optimizer=None):
    training = optimizer is not None
    if not training:
        model.eval()
    loss_sum, labels, outputs = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, target in tqdm(loader, leave=False, disable=None):
            images, target = images.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if criterion is not None:
                loss = criterion(logits, target)
                loss_sum += loss.item() * len(target)
            if training:
                loss.backward()
                optimizer.step()
            labels.append(target.cpu())
            outputs.append(logits.detach().cpu())
    truth = torch.cat(labels).numpy()
    return loss_sum / len(truth), truth, torch.cat(outputs)


def fit(config, train, val, device, out=None):
    """只使用训练、验证样本。调参试验不写入最终模型目录。"""
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch_size = config["batch_size"]
    train_loader = DataLoader(FaceDataset(train, training=True), batch_size, shuffle=True)
    val_loader = DataLoader(FaceDataset(val), batch_size)
    model = build_model(len(config["classes"]), config["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # 优化器包含第二阶段待解冻的层。冻结期没有梯度，不会更新这些参数。
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    best_loss, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, config["epochs"] + 1):
        train_mode(model, epoch, config["freeze_epochs"], config["pretrained"])
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        for split, loader, opt in (("train", train_loader, optimizer), ("val", val_loader, None)):
            loss, truth, logits = run_epoch(model, loader, device, criterion, opt)
            probs = logits.softmax(dim=1).numpy()
            row[f"{split}_loss"] = loss
            row.update({f"{split}_{key}": value for key, value in metrics(truth, probs).items()})
        history.append(row)
        scheduler.step()
        print(f"Epoch {epoch:02d} | val loss {row['val_loss']:.4f} | "
              f"accuracy {row['val_accuracy']:.4f} | macro-F1 {row['val_macro_f1']:.4f} | "
              f"macro-AUC {row['val_macro_auc']:.4f}", flush=True)
        if row["val_loss"] < best_loss:
            best_loss, best_epoch = row["val_loss"], epoch
            if out is not None:
                torch.save({"config": config, "epoch": epoch, "state_dict": model.state_dict()},
                           out / "best.pth")
        elif epoch - best_epoch >= config["patience"]:
            break
    if out is not None:
        save_history(out, history)
    return best_loss


def tune(config, train, val, device, out, trials):
    import optuna

    def objective(trial):
        params = {
            "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "patience": trial.suggest_int("patience", 2, 5),
        }
        return fit({**config, **params}, train, val, device)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config["seed"]))
    study.optimize(objective, n_trials=trials)
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "val_loss", *study.best_params])
        for trial in study.trials:
            writer.writerow([trial.number, trial.value, *[trial.params[k] for k in study.best_params]])
    return {**config, **study.best_params}


def restrict_to_paper(classes, samples, logits):
    """七分类模型的附加对照：仅针对三类真值，在三列原始分数上重新做 softmax。"""
    columns = [classes.index(name) for name in PAPER_CLASSES]
    remap = {old: new for new, old in enumerate(columns)}
    rows = [i for i, (_, label) in enumerate(samples) if label in remap]
    subset = [(samples[i][0], remap[samples[i][1]]) for i in rows]
    probs = logits[rows][:, columns].softmax(dim=1).numpy()
    return subset, probs


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ))
    requested = (VALENCE_CLASSES if args.valence else PAPER_CLASSES if args.shared_split
                 else CLASS_SETS.get(args.classes))
    if args.evaluate:
        checkpoint = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        classes = tuple(config["classes"])
        if classes not in (ALL_CLASSES, PAPER_CLASSES, VALENCE_CLASSES) or (requested and classes != requested):
            raise ValueError("指定类别与权重中的标签或顺序不匹配")
    else:
        classes = requested or PAPER_CLASSES
        config = {
            "classes": classes, "seed": args.seed, "per_class": args.per_class,
            "shared_split": classes != PAPER_CLASSES or args.shared_split,
            "epochs": args.epochs, "freeze_epochs": args.freeze_epochs,
            "lr": args.lr, "batch_size": args.batch_size, "patience": args.patience,
            "pretrained": not args.no_pretrained,
        }

    root = args.data_dir or Path("data/fer2013")
    if args.data_dir is None and not root.exists():
        import kagglehub
        root = Path(kagglehub.dataset_download("msambare/fer2013"))
    shared = classes != PAPER_CLASSES or (not args.evaluate and args.shared_split)
    source_classes = ALL_CLASSES if shared else PAPER_CLASSES
    source_test = test_samples(root, source_classes)
    test = map_samples(source_test, classes) if shared else source_test
    prefix = "valence" if classes == VALENCE_CLASSES else f"fer{len(classes)}"
    out = args.output or Path("runs") / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"FER2013 {classes} | data={root} | device={device} | output={out}", flush=True)
    if not args.evaluate:
        train, val, excluded = training_splits(root, source_classes, args.seed, args.per_class, test=source_test)
        if shared:
            train = map_samples(train, classes)
            val = map_samples(val, classes)
        with (out / "excluded.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "reason"])
            writer.writerows((p.relative_to(root), reason) for p, reason in excluded)
        print("Train exclusions:", dict(Counter(reason for _, reason in excluded)))
        print(f"Train n={len(train)} | Val n={len(val)} | Test n={len(test)}", flush=True)
        save_splits(out, root, classes, {"train": train, "val": val, "test": test})
        if args.prepare_only:
            write_json(out / "config.json", config)
            return
        if args.trials:
            config = tune(config, train, val, device, out, args.trials)
        fit(config, train, val, device, out)
        checkpoint = torch.load(out / "best.pth", map_location="cpu", weights_only=True)
    else:
        save_splits(out, root, classes, {"test": test})

    # 划分时仅对照测试图片的内容去重，模型选择完成后才对测试集推理和计算指标。
    print(f"Evaluating best epoch {checkpoint['epoch']}", flush=True)
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    write_json(out / "config.json", {**config, "best_epoch": checkpoint["epoch"]})
    loader = DataLoader(FaceDataset(test), batch_size=args.batch_size)
    _, truth, logits = run_epoch(model, loader, device)
    save_test(out, root, classes, test, truth, logits.softmax(dim=1).numpy())
    if len(classes) == 7:
        print("Additional comparison: 7-class model restricted to happy, neutral, surprise")
        subset, probs = restrict_to_paper(classes, test, logits)
        comparison = out / "restricted_3"
        comparison.mkdir()
        save_test(comparison, root, PAPER_CLASSES, subset,
                  np.array([label for _, label in subset]), probs)


if __name__ == "__main__":
    main()
