"""Opt-in backward-only integration check on a DDR training annotation."""

import csv
import os

import pytest
import torch
from torch import nn

from src.data_processing.datasets import PROJECT_ROOT, PatchDataset
from src.models.paper_patch_unet import PaperPatchUNet
from src.training.train_paper_patch_unet import PATCH_SETTINGS, encode_paper_targets


@pytest.mark.skipif(
    os.environ.get("RUN_PAPER_DDR_INTEGRATION") != "1",
    reason="set RUN_PAPER_DDR_INTEGRATION=1 to check local DDR training data",
)
def test_positive_ddr_patch_backward_without_an_optimizer_update(tmp_path):
    source = PROJECT_ROOT / "data" / "splits" / "ddr" / "train.csv"
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        row = next(item for item in reader if item["image_id"] == "007-1774-100")
        fields = reader.fieldnames
    for field, folder in (("image_path", "images"), ("mask_path", "masks")):
        path = (PROJECT_ROOT / row[field]).resolve()
        assert path.is_relative_to(PROJECT_ROOT / "data" / "raw" / "ddr" / folder / "train")
        if not path.is_file():
            pytest.skip("local DDR training image or annotation is unavailable")
        row[field] = str(path)
    # Give PatchDataset just the permitted training manifest so its normal
    # split-isolation check never looks at the repository's test manifest.
    manifest = tmp_path / "data" / "splits" / "ddr" / "train.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    dataset = PatchDataset(root=tmp_path, split="train", **PATCH_SETTINGS)
    assert len(dataset) == 9
    sample = next(patch for patch in dataset if patch["mask"].any())

    binary = sample["mask"].unsqueeze(0)
    target = encode_paper_targets(binary)
    positive_pixels = int(torch.count_nonzero(binary))
    assert positive_pixels > 0 and torch.equal(target[:, 1:2], binary)
    assert not target[:, (0, 2)].any()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = PaperPatchUNet().eval()
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    probabilities = model(sample["image"].unsqueeze(0))
    assert probabilities.shape == target.shape == (1, 3, 256, 256)
    assert torch.isfinite(probabilities).all()
    loss = nn.MSELoss()(probabilities, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(param.grad is not None and param.grad.isfinite().all() for param in model.parameters())
    assert any(param.grad.any() for param in model.parameters())
    torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
    print(
        f"DDR train {sample['image_id']} at {sample['coordinate'].tolist()}, "
        f"{positive_pixels} binary and green pixels, MSE {loss.item():.9f}"
    )
