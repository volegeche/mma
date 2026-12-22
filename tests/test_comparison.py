import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from torch import nn

from build_densenet import main as train
from compare_fer2013 import main, summarize
from fer2013 import ALL_CLASSES, VALENCE_CLASSES, aggregate_valence, map_samples, valence_indices


class ComparisonTest(unittest.TestCase):
    def test_mapping_preserves_samples(self):
        samples = [(Path(name), i) for i, name in enumerate(ALL_CLASSES)]
        for surprise, expected in (("neutral", [0, 0, 0, 2, 1, 0, 1]),
                                   ("positive", [0, 0, 0, 2, 1, 0, 2])):
            mapped = map_samples(samples, VALENCE_CLASSES, surprise)
            self.assertEqual(mapped, [(p, expected[i]) for p, i in samples])
            np.testing.assert_array_equal(aggregate_valence(np.eye(7), surprise).argmax(1), expected)
        with self.assertRaises(ValueError):
            valence_indices("other")

    def test_probability_mass_not_top_label(self):
        # 单一最大类别是开心，四种负向表情的总概率更大。
        p = np.array([[0.15, 0.1, 0.1, 0.3, 0.1, 0.1, 0.15]])
        np.testing.assert_allclose(aggregate_valence(p), [[0.45, 0.25, 0.30]])
        np.testing.assert_allclose(aggregate_valence(p, "positive"), [[0.45, 0.10, 0.45]])
        with self.assertRaises(ValueError):
            aggregate_valence(p[:, :3])

    def test_full_run_replay_and_mismatch_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, count in (("train", 5), ("test", 2)):
                for i, name in enumerate(ALL_CLASSES):
                    directory = root / split / name
                    directory.mkdir(parents=True)
                    for j in range(count):
                        value = i * 25 + j + (10 if split == "test" else 0)
                        Image.new("L", (48, 48), value).save(directory / f"{j}.png")
            # 七类去重时，论文表情与另一个类别的测试图片重合也必须剔除。
            (root / "train/happy/extra.png").write_bytes((root / "test/angry/0.png").read_bytes())
            out = root / "runs"
            common = ["--data-dir", str(root), "--device", "cpu"]
            def tiny(n, pretrained):
                return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, n))
            with patch("build_densenet.build_model", side_effect=tiny):
                result = main(common + ["--no-pretrained", "--per-class", "2", "--epochs", "1",
                                        "--output", str(out)])
                self.assertEqual(result, main(["--summarize", str(out)]))
                ckpt = str(out / "valence/best.pth")
                train(common + ["--evaluate", ckpt, "--output", str(root / "reload")])
                with self.assertRaises(ValueError):
                    train(common + ["--evaluate", ckpt, "--classes", "3"])
            self.assertEqual(json.loads((out / "valence/test.json").read_text()),
                             json.loads((root / "reload/test.json").read_text()))
            self.assertEqual(len(result["test"]), 6)
            self.assertEqual(result["test"]["seven"]["n"], 14)
            self.assertEqual(result["test"]["paper"]["n"], 6)
            self.assertIn("extra.png", (out / "paper/excluded.csv").read_text())
            for name, n in (("paper", 6), ("valence", 14)):
                counts = result["paired"][name]
                self.assertEqual(sum(v for k, v in counts.items() if k != "accuracy_delta_pp"), n)
            path = out / "paper/predictions.csv"
            with path.open() as f:
                rows = list(csv.reader(f))
            with path.open("w", newline="") as f:
                csv.writer(f).writerows([rows[0], *rows[:0:-1]])
            with self.assertRaisesRegex(ValueError, "顺序"):
                summarize(out)
