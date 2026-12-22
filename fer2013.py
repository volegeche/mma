"""FER2013 数据选择、分层划分和预处理。所有操作只读原图。"""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


# 论文只研究这三种表情。其余四类保留原始语义，七分类对照时重新启用。
PAPER_CLASSES = ("happy", "neutral", "surprise")
ALL_CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
CLASS_SETS = {3: PAPER_CLASSES, 7: ALL_CLASSES}


def image_paths(root: Path, split: str, name: str):
    folder = root / split / name
    if not folder.is_dir():
        raise FileNotFoundError(f"缺少 FER2013 目录 {folder}")
    paths = sorted(p for p in folder.iterdir() if p.is_file()
                   and not p.name.startswith(".") and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"类别目录中没有图片：{folder}")
    return paths


def unique_training_images(root, classes, test):
    """仅比较所选类别的文件内容。保留原始测试集，排除训练侧重复和冲突标注。"""
    test_ids = {sha256(p.read_bytes()).digest() for p, _ in test}
    groups = defaultdict(list)
    for name in classes:
        for path in image_paths(root, "train", name):
            groups[sha256(path.read_bytes()).digest()].append(path)

    kept, excluded = defaultdict(list), []
    for digest, paths in groups.items():
        if digest in test_ids:
            reason = "also_in_test"
        elif len({p.parent.name for p in paths}) > 1:
            reason = "conflicting_train_labels"
        else:
            first, *paths = paths
            kept[first.parent.name].append(first)
            reason = "duplicate_in_train"
        excluded.extend((p, reason) for p in paths)
    return kept, excluded


def training_splits(root, classes, seed, per_class, *, test, val_fraction=0.2):
    """先去重，再逐类划分验证集，最后仅平衡训练集。"""
    kept, excluded = unique_training_images(root, classes, test)
    train, val = [], []
    for label, name in enumerate(classes):
        paths = kept[name]
        if len(paths) < 2:
            raise ValueError(f"{name} 去重后至少需要两张训练图片才能划分验证集")
        # 按固定种子生成逐图随机顺序，增减少量文件不会打乱其余图片的相对顺序。
        paths.sort(key=lambda p: sha256(f"{seed}:{name}:{p.name}".encode()).digest())
        n_val = max(1, round(len(paths) * val_fraction))
        val.extend((p, label) for p in paths[:n_val])
        pool = paths[n_val:]
        # 多数类无放回下采样，少数类仅在训练集内补足。0 表示全部使用。
        if per_class:
            copies, extra = divmod(per_class, len(pool))
            pool = pool * copies + pool[:extra]
        train.extend((p, label) for p in pool)
    return train, val, excluded


def test_samples(root, classes):
    return [(p, label) for label, name in enumerate(classes)
            for p in image_paths(root, "test", name)]


class FaceDataset(Dataset):
    def __init__(self, samples, training=False):
        self.samples = samples
        steps = [A.Resize(224, 224)]
        if training:
            steps.extend([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.Affine(translate_percent=(-0.05, 0.05), rotate=(-10, 10), p=0.5),
            ])
        self.transform = A.Compose([
            *steps, A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3), ToTensorV2()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
        return self.transform(image=rgb)["image"], label
