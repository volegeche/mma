"""离线回归测试，只生成临时图片，不下载 FER2013 或预训练权重。"""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from build_densenet import build_model, main, parse_args, restrict_to_paper, train_mode
from fer2013 import ALL_CLASSES, PAPER_CLASSES, FaceDataset, test_samples as collect_test, training_splits
from fer_report import metrics


class FerTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for split, n in (("train", 5), ("test", 2)):
            for i, name in enumerate(ALL_CLASSES):
                folder = self.root / split / name
                folder.mkdir(parents=True)
                for j in range(n):
                    intensity = 30 * i + j + (10 if split == "test" else 0)
                    Image.new("L", (48, 48), intensity).save(folder / f"{j}.png")

    def test_classes_sampling_and_split_isolation(self):
        self.assertEqual(PAPER_CLASSES, ("happy", "neutral", "surprise"))
        self.assertEqual(ALL_CLASSES, ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"))
        self.assertEqual(parse_args([]).per_class, 1000)
        for count in (0, 2, 9):
            test = collect_test(self.root, PAPER_CLASSES)
            train, val, excluded = training_splits(self.root, PAPER_CLASSES, 42, count, test=test)
            self.assertEqual(excluded, [])
            self.assertEqual(len(train), 3 * (count or 4))
            self.assertEqual(len(val), 3)
            self.assertEqual(len(test), 6)
            self.assertTrue({p for p, _ in train}.isdisjoint(p for p, _ in val))
            self.assertTrue(all(p.parent.parent.name == "train" for p, _ in train + val))
            self.assertTrue(all(p.parent.parent.name == "test" for p, _ in test))
            self.assertTrue(all(p.parent.name == PAPER_CLASSES[y] for p, y in train + val + test))
            full = training_splits(self.root, ALL_CLASSES, 42, count,
                                   test=collect_test(self.root, ALL_CLASSES))
            for small, large in zip((train, val), full):
                self.assertEqual([p for p, _ in small],
                                 [p for p, _ in large if p.parent.name in PAPER_CLASSES])
        self.assertEqual(len(collect_test(self.root, ALL_CLASSES)), 14)
        self.assertEqual(FaceDataset(test)[0][0].shape, (3, 224, 224))

    def test_image_leakage_and_conflicts(self):
        happy = self.root / "train" / "happy"
        (happy / "a.png").write_bytes((happy / "0.png").read_bytes())
        test_bytes = (self.root / "test" / "neutral" / "0.png").read_bytes()
        (happy / "b.png").write_bytes(test_bytes)
        conflict = (self.root / "train" / "neutral" / "0.png").read_bytes()
        (happy / "c.png").write_bytes(conflict)
        train, val, excluded = training_splits(self.root, PAPER_CLASSES, 42, 0,
                                              test=collect_test(self.root, PAPER_CLASSES))
        self.assertCountEqual([r for _, r in excluded], [
            "duplicate_in_train", "also_in_test", "conflicting_train_labels", "conflicting_train_labels"
        ])
        data = [p.read_bytes() for p, _ in train + val]
        self.assertEqual(len(data), len(set(data)))
        self.assertNotIn(test_bytes, data)
        self.assertNotIn(conflict, data)
        self.assertEqual(len(collect_test(self.root, PAPER_CLASSES)), 6)

    def test_missing_class_not_silently_renumbered(self):
        (self.root / "test" / "fear").rename(self.root / "test" / "unused")
        self.assertEqual(len(collect_test(self.root, PAPER_CLASSES)), 6)
        with self.assertRaisesRegex(FileNotFoundError, "fear"):
            collect_test(self.root, ALL_CLASSES)

    def test_macro_auc_uses_scores(self):
        y = np.array([0, 1, 2])
        p = np.array([[0.6, 0.3, 0.1], [0.45, 0.5, 0.05], [0.4, 0.21, 0.39]])
        result = metrics(y, p)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 1) / 3)
        self.assertEqual(result["macro_auc"], 1.0)

    def test_candidate_restriction_keeps_second_choice(self):
        samples = collect_test(self.root, ALL_CLASSES)
        logits = torch.zeros(len(samples), 7)
        logits[:, 0] = 1000
        for i, (_, label) in enumerate(samples):
            if label != 0:
                logits[i, label] = 2
        subset, probs = restrict_to_paper(ALL_CLASSES, samples, logits)
        self.assertEqual(subset, collect_test(self.root, PAPER_CLASSES))
        np.testing.assert_array_equal(probs.argmax(1), [0, 0, 1, 1, 2, 2])
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)

    def test_freezing_includes_batch_norm(self):
        model = build_model(3, pretrained=False)
        train_mode(model, 1, 1, pretrained=True)
        self.assertFalse(any(p.requires_grad for p in model.features.parameters()))
        self.assertFalse(model.features.norm5.training)
        self.assertTrue(model.classifier[1].weight.requires_grad)
        train_mode(model, 2, 1, pretrained=True)
        self.assertFalse(model.features.norm0.training)
        self.assertTrue(model.features.norm5.training)
        self.assertTrue(all(p.requires_grad for p in model.features.denseblock4.parameters()))
        self.assertEqual(model.classifier[1].out_features, 3)

    def test_train_and_reload_both_modes(self):
        # 集成测试替换主干加快运行。实际 DenseNet 的分类头和冻结逻辑在上一项单测覆盖。
        def tiny_model(n, pretrained):
            return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, n))

        common = ["--data-dir", str(self.root), "--device", "cpu", "--batch-size", "8"]
        with patch("build_densenet.build_model", side_effect=tiny_model):
            for n in (3, 7):
                out = self.root / f"run{n}"
                selection = [] if n == 3 else ["--classes", "7"]
                main(common + selection + ["--epochs", "1", "--per-class", "2",
                                           "--no-pretrained", "--output", str(out)])
                report = json.loads((out / "test.json").read_text())
                self.assertEqual(report["n"], 2 * n)
                with (out / "predictions.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 2 * n)
                if n == 7:
                    restricted = json.loads((out / "restricted_3/test.json").read_text())
                    self.assertEqual(restricted["classes"], list(PAPER_CLASSES))
                    self.assertEqual(restricted["n"], 6)
                rerun = self.root / f"repeat{n}"
                main(common + ["--evaluate", str(out / "best.pth"), "--output", str(rerun)])
                self.assertEqual(json.loads((rerun / "test.json").read_text()), report)


if __name__ == "__main__":
    unittest.main()
