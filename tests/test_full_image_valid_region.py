import json

import pytest
import torch
from torch import nn

from src.evaluation import full_image_valid_region as evaluator
from src.evaluation.full_image import evaluate_full_images


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ],
)
def test_sha256_file_known_digests_without_file_digest(
    tmp_path, monkeypatch, payload, expected
):
    path = tmp_path / "input.bin"
    path.write_bytes(payload)
    monkeypatch.delattr(evaluator.hashlib, "file_digest", raising=False)

    assert evaluator._sha256_file(path) == expected
    assert path.read_bytes() == payload


def test_sha256_file_binary_data_spanning_multiple_chunks(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 10000
    path = tmp_path / "large.bin"
    path.write_bytes(payload)
    expected = evaluator.hashlib.sha256(payload).hexdigest()
    monkeypatch.delattr(evaluator.hashlib, "file_digest", raising=False)

    assert evaluator._sha256_file(path) == expected
    assert path.read_bytes() == payload


class ConstantLogit(nn.Module):
    def __init__(self, logit=1.0):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.logit = logit

    def forward(self, patches):
        return torch.full_like(patches[:, :1], self.logit) + self.anchor * 0


def test_dual_evaluation_reconstructs_once_and_matches_baseline(monkeypatch):
    dataset = [
        {
            "image_id": "a",
            "image": torch.full((3, 8, 8), 20 / 255),
            "mask": torch.zeros(1, 8, 8),
            "valid_mask": torch.ones(1, 8, 8),
        },
        {
            "image_id": "b",
            "image": torch.zeros(3, 8, 8),
            "mask": torch.zeros(1, 8, 8),
            "valid_mask": torch.ones(1, 8, 8),
        },
    ]
    calls = []

    def reconstruct(model, image, patch_size, stride, batch_size, device):
        calls.append(image)
        return torch.full((1, 8, 8), 0.75)

    monkeypatch.setattr(evaluator, "reconstruct_probability_map", reconstruct)
    before = [
        {
            key: value.clone()
            for key, value in sample.items()
            if isinstance(value, torch.Tensor)
        }
        for sample in dataset
    ]
    report = evaluator.evaluate_full_images_with_fov(ConstantLogit(), dataset, "cpu")
    assert len(calls) == len(dataset)
    expected = evaluate_full_images(
        ConstantLogit(),
        dataset,
        patch_size=8,
        stride=4,
        batch_size=8,
        threshold=0.5,
        device="cpu",
    )

    assert len(calls) == len(dataset)
    assert report["inference"]["reconstructions_per_image"] == 1
    for key in ("dice", "iou", "precision", "sensitivity", "lesion_sensitivity"):
        assert report["original"][key] == expected[key]
    assert report["fov_restricted"]["region_coverage"] == 0.5
    assert all(
        torch.equal(sample[key], saved[key])
        for sample, saved in zip(dataset, before)
        for key in saved
    )


def test_fov_overlay_saves_deterministic_six_images(tmp_path):
    dataset = [
        {
            "image_id": str(index),
            "image": torch.full((3, 2, 2), 14 / 255),
            "valid_mask": torch.ones(1, 2, 2),
        }
        for index in range(6)
    ]
    overlay_dir = tmp_path / "overlays"
    saved = evaluator.save_fov_overlays(dataset, overlay_dir, count=6)
    assert len(saved) == 6
    assert all(
        (overlay_dir / f"{i + 1:02d}_index_{i:03d}.png").is_file() for i in range(6)
    )
    with pytest.raises(FileExistsError):
        evaluator.save_fov_overlays(dataset, overlay_dir, count=6)


@pytest.mark.parametrize(
    "bad_valid",
    [
        torch.full((1, 2, 2), 0.5),
        torch.full((1, 2, 2), float("nan")),
        torch.full((1, 2, 2), float("inf")),
        torch.ones(1, 1, 2),
    ],
)
def test_valid_mask_checked_before_boolean_conversion_and_inference(
    monkeypatch, bad_valid
):
    sample = {
        "image_id": "invalid",
        "image": torch.zeros(3, 2, 2),
        "mask": torch.zeros(1, 2, 2),
        "valid_mask": bad_valid,
    }
    monkeypatch.setattr(
        evaluator,
        "reconstruct_probability_map",
        lambda *args: pytest.fail("inference should not run"),
    )
    with pytest.raises(ValueError):
        evaluator.evaluate_full_images_with_fov(ConstantLogit(), [sample], "cpu")


def test_full_evaluator_matches_existing_optimized_evaluator_with_real_reconstruction():
    from src.evaluation.full_image_optimized import evaluate_full_images as baseline

    sample = {
        "image_id": "real_inference",
        "image": torch.full((3, 256, 256), 20 / 255),
        "mask": torch.zeros(1, 256, 256),
        "valid_mask": torch.ones(1, 256, 256),
    }
    sample["mask"][0, 4:6, 4:6] = 1
    model = ConstantLogit()
    expected = baseline(model, [sample], 256, 128, 8, 0.5, "cpu")
    actual = evaluator.evaluate_full_images_with_fov(model, [sample], "cpu")
    for key, value in expected.items():
        if key == "image_ids":
            assert actual[key] == value
        elif key == "per_image":
            assert actual["original_per_image"] == value
        else:
            assert actual["original"][key] == value
            if key != "threshold":
                assert actual["fov_restricted"][key] == value


def test_overlays_only_requires_no_checkpoint_or_inference(tmp_path, monkeypatch):
    dataset = [
        {
            "image_id": str(i),
            "image": torch.full((3, 2, 2), 14 / 255),
            "mask": torch.zeros(1, 2, 2),
            "valid_mask": torch.ones(1, 2, 2),
        }
        for i in range(6)
    ]
    output = tmp_path / "preview"
    monkeypatch.setattr(
        "sys.argv", ["evaluate", "--overlays-only", "--output-dir", str(output)]
    )
    monkeypatch.setattr(evaluator, "RetinalDataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(evaluator, "EXPECTED_VALID_IMAGES", 6)
    monkeypatch.setattr(
        evaluator, "load_model", lambda *args: pytest.fail("no model load")
    )
    evaluator.main()
    assert len(json.loads((output / "overlay_manifest.json").read_text())) == 6
    assert not (output / "report.json").exists()
    with pytest.raises(SystemExit):
        evaluator.main()


def test_full_cli_report_and_checkpoint_preservation(tmp_path, monkeypatch):
    import hashlib

    from src.models.patch_unet import PatchUNet
    from src.training.checkpoints import save_checkpoint

    monkeypatch.delattr(hashlib, "file_digest", raising=False)

    class ValidationImages(list):
        root = tmp_path

    dataset = ValidationImages(
        [
            {
                "image_id": str(i),
                "image": torch.full((3, 2, 2), 14 / 255),
                "mask": torch.zeros(1, 2, 2),
                "valid_mask": torch.ones(1, 2, 2),
            }
            for i in range(6)
        ]
    )
    manifest = tmp_path / "data/splits/ddr/valid.csv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("test manifest", encoding="utf-8")
    checkpoint_path = tmp_path / "best.pt"
    model = PatchUNet(channels=(4, 8))
    save_checkpoint(checkpoint_path, model, None, 50, {"threshold": 0.5}, {})
    checkpoint_before = checkpoint_path.read_bytes()
    output = tmp_path / "experiment"
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate",
            "--checkpoint",
            str(checkpoint_path),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
        ],
    )
    monkeypatch.setattr(evaluator, "RetinalDataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(evaluator, "EXPECTED_VALID_IMAGES", 6)
    calls = []

    def reconstruct(*args):
        assert len(list((output / "fov_overlays").glob("*.png"))) == 6
        calls.append(args[1])
        return torch.zeros(1, 2, 2)

    monkeypatch.setattr(evaluator, "reconstruct_probability_map", reconstruct)
    evaluator.main()
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert len(calls) == 6
    assert report["original"]["empty_images"] == 6
    assert report["fov_restricted"]["empty_images"] == 6
    assert report["fov_restricted"]["excluded_ground_truth_pixel_percentage"] is None
    assert (
        report["experiment"]["checkpoint_sha256"]
        == hashlib.sha256(checkpoint_before).hexdigest()
    )
    assert (
        report["experiment"]["validation_manifest_sha256"]
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert checkpoint_path.read_bytes() == checkpoint_before
    assert not (output / "best.pt").exists()
