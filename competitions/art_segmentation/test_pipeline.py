"""Synthetic tests only; generated files are not competition predictions."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from core import (CLASS_IDS, audit_dataset, dice_pairs, grouped_split, image_id,
                  images, rle_decode, rle_encode, validate_submission)
from network import PaintingDataset, UNet, segmentation_loss, probabilities_at_original_size
from run import main, seed_everything, training_class_weights


def fake_dataset(root, count=10):
    rng = np.random.default_rng(73)
    for i in range(count):
        rel = Path(f"realism/artist-{i // 2}/painting_{i}.jpg")
        path = root / "train" / rel
        label = root / "train_labels" / rel.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        rgb = rng.integers(0, 80, (48, 64, 3), dtype=np.uint8)
        mask = np.zeros((48, 64), dtype=np.uint8)
        rgb[8:40, 16:44] = (200, 120, 100)
        mask[8:40, 16:44] = 15
        mask[0, :] = 255
        Image.fromarray(rgb).save(path)
        Image.fromarray(mask).save(label)
    path = root / "test/unseen/cubism/test-artist/painting_with_underscores.jpg"
    path.parent.mkdir(parents=True)
    Image.fromarray(rng.integers(0, 255, (37, 51, 3), dtype=np.uint8)).save(path)


class ContractTests(unittest.TestCase):
    def test_rle_column_major_one_based_and_empty(self):
        m = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
        self.assertEqual(rle_encode(m), "2 3")
        np.testing.assert_array_equal(rle_decode("2 3", (2, 3)), m)
        self.assertEqual(rle_encode(np.ones((20, 10))), "1 200")
        self.assertEqual(rle_encode(np.zeros((2, 4))), "-")
        self.assertEqual(int(rle_decode("-", (3, 4)).sum()), 0)

    def test_random_rle_roundtrips(self):
        rng = np.random.default_rng(14)
        for h, w in [(1, 1), (1, 15), (11, 1), (23, 17)]:
            for _ in range(10):
                m = rng.random((h, w)) > .7
                np.testing.assert_array_equal(rle_decode(rle_encode(m), m.shape), m)

    def test_reject_bad_rle(self):
        for value in ["", " ", None, "0 1", "1 0", "1 -2", "1", "6 2", "4 2 2 1", "1 3 2 2", "nan", "1.0 2"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                rle_decode(value, (2, 3))

    def test_exact_metric_and_void(self):
        gt = np.array([[15, 0], [0, 255]], dtype=np.uint8)
        p = np.zeros((12, 2, 2), dtype=bool)
        person = CLASS_IDS.index(15)
        d, _, _ = dice_pairs(p, gt)
        self.assertEqual(d[person], 0)
        self.assertAlmostEqual(d.mean(), 11 / 12)
        p[person] = True
        d, _, _ = dice_pairs(p, gt)
        self.assertEqual(d[person], .5)  # 2*1/(3+1), void excluded; background FP included.
        p[CLASS_IDS.index(11), 1, 0] = True
        d, _, _ = dice_pairs(p, gt)
        self.assertEqual(d[CLASS_IDS.index(11)], 0)

    def test_full_submission_8616_rows_and_unseen_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test = root / "test"
            paths = []
            for i in range(718):
                path = test / (f"unseen/cubism/artist/p_{i}.jpg" if i % 2 else f"realism/artist/p_{i}.jpg")
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (3, 2), (i % 255, 0, 0)).save(path)
                paths.append(path)
            output = root / "synthetic.csv"
            with output.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Id", "EncodedPixel"])
                for path in paths:
                    for cls in CLASS_IDS:
                        writer.writerow([image_id(path, test, cls), "1 6" if cls == 11 else "-"])
            check = validate_submission(output, test)
            self.assertEqual(check["rows"], 8616)
            self.assertEqual(check["nonempty_rows"], 718)
            self.assertEqual(image_id(paths[1], test, 11), "unseen/cubism/artist/p_1_11")
            content = output.read_text()
            for invalid in [content.replace("Id,EncodedPixel", "image,class_id,rle"),
                            content + "realism/artist/p_0_3,-\n",
                            content.replace("realism/artist/p_0_3,-", "realism/artist/p_0_3,"),
                            "\n".join(content.splitlines()[:-1]) + "\n"]:
                output.write_text(invalid)
                with self.assertRaises(ValueError):
                    validate_submission(output, test)

    def test_group_split_prevents_artist_and_duplicate_leakage(self):
        records = [{"artist": str(i // 2), "sha256": str(i), "image": str(i),
                    "class_pixels": [int(i % 3 == 0)] * 12} for i in range(20)]
        records[8]["sha256"] = records[0]["sha256"]
        a, b = grouped_split(records)
        self.assertTrue(a and b)
        for field in ["artist", "sha256"]:
            self.assertFalse({r[field] for r in a} & {r[field] for r in b})
        self.assertEqual((a, b), grouped_split(records))

    def test_audit_and_invalid_mask_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_dataset(root)
            data = audit_dataset(root, expected_test=1)
            self.assertEqual(len(data["train"]), 10)
            label = root / data["train"][0]["label"]
            original = label.read_bytes()
            Image.new("L", (64, 48), 2).save(label)
            with self.assertRaisesRegex(ValueError, "Unexpected class"):
                audit_dataset(root, 1)
            label.write_bytes(original)
            images(root / "test")[0].write_bytes(images(root / "train")[0].read_bytes())
            with self.assertRaisesRegex(ValueError, "overlap"):
                audit_dataset(root, 1)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gradient_learning_and_original_dimensions(self):
        seed_everything(21, torch.device("cpu"))
        model = UNet(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        x = torch.randn(2, 3, 64, 64)
        target = torch.zeros(2, 64, 64, dtype=torch.long)
        target[:, 16:48, 16:48] = 10
        losses = []
        for _ in range(4):
            optimizer.zero_grad()
            loss = segmentation_loss(model(x), target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0])
        model.eval()
        for flip in (False, True):
            p = probabilities_at_original_size(model, Image.new("RGB", (51, 37)), 64, torch.device("cpu"), flip)
            self.assertEqual(p.shape, (12, 37, 51))
            self.assertTrue(np.isfinite(p).all())

    def test_padding_is_ignored_and_mask_values_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_dataset(root)
            record = audit_dataset(root, 1)["train"]
            x, y = PaintingDataset(root, record, 64)[0]
            self.assertEqual(tuple(x.shape), (3, 64, 64))
            self.assertTrue(set(y.unique().tolist()).issubset({0, 10, 255}))
            self.assertIn(255, y.unique().tolist())
            logits = torch.randn(1, 13, 64, 64, requires_grad=True)
            loss = segmentation_loss(logits, torch.full((1, 64, 64), 255))
            self.assertEqual(loss.item(), 0)
            loss.backward()

    def test_class_balance_uses_training_frequency_and_increases_rare_gradient(self):
        r = {"height": 100, "width": 100, "void_pixels": 10, "class_pixels": [0] * 12}
        r["class_pixels"][0], r["class_pixels"][9] = 10, 1000
        weights = training_class_weights([r])
        self.assertEqual(weights[1], 5)
        self.assertEqual(weights[7], 1)  # Missing dining table.
        self.assertLess(weights[0], weights[10])
        target = torch.zeros(1, 4, 4, dtype=torch.long)
        target[0, 0, 0] = 1
        a = torch.zeros(1, 13, 4, 4, requires_grad=True)
        b = a.detach().clone().requires_grad_(True)
        segmentation_loss(a, target).backward()
        segmentation_loss(b, target, weights).backward()
        self.assertGreater(abs(b.grad[0, 1, 0, 0]), abs(a.grad[0, 1, 0, 0]))

    def test_end_to_end_training_checkpoint_prediction(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fake_dataset(root)
            out = root / "run"
            main(["train", "--data", str(root), "--out", str(out), "--init", "scratch",
                  "--epochs", "2", "--size", "64", "--batch-size", "2", "--workers", "0",
                  "--device", "cpu", "--expected-test", "1"])
            self.assertTrue((out / "best.pt").is_file())
            self.assertTrue((out / "report.md").is_file())
            csv_path = root / "synthetic_predictions.csv"
            main(["predict", "--test-dir", str(root / "test"), "--checkpoint", str(out / "best.pt"),
                  "--out", str(csv_path), "--device", "cpu", "--expected-test", "1"])
            self.assertEqual(validate_submission(csv_path, root / "test", 1)["rows"], 12)
            repeat = root / "repeat"
            main(["train", "--data", str(root), "--out", str(repeat), "--init", "scratch",
                  "--epochs", "2", "--size", "64", "--batch-size", "2", "--workers", "0",
                  "--device", "cpu", "--expected-test", "1"])
            first = torch.load(out / "best.pt", weights_only=True)
            second = torch.load(repeat / "best.pt", weights_only=True)
            self.assertEqual(first["epoch"], second["epoch"])
            self.assertEqual(first["validation_with_selected_tta"], second["validation_with_selected_tta"])
            for key in first["state_dict"]:
                self.assertTrue(torch.equal(first["state_dict"][key], second["state_dict"][key]), key)
            warm = root / "warm"
            main(["train", "--data", str(root), "--out", str(warm), "--init", "scratch",
                  "--epochs", "3", "--stop-after", "1", "--size", "64", "--batch-size", "2",
                  "--workers", "0", "--device", "cpu", "--expected-test", "1", "--class-balance",
                  "--warm-start", str(out / "best.pt")])
            self.assertTrue((warm / "best.pt").is_file())
            import json
            self.assertEqual(len(json.loads((warm / "history.json").read_text())), 1)
            import sys
            from unittest.mock import patch
            from select_inference import main as select_main
            selected = root / "selected"
            with patch.object(sys, "argv", ["select_inference.py", "--data", str(root), "--runs", str(out),
                                            str(warm), "--out", str(selected), "--sizes", "64", "--device", "cpu"]):
                select_main()
            self.assertTrue((selected / "selected.pt").is_file())
            self.assertEqual(len(json.loads((selected / "selection.json").read_text())), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
