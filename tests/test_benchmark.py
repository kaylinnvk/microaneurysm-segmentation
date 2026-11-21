import torch
from torch import nn

from src.evaluation.benchmark import benchmark_inference


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x[:, :1] + self.bias


def test_benchmark_reports_patch_batch_and_full_image_times():
    model = TinyModel()
    patches = torch.rand(3, 3, 8, 8)
    result = benchmark_inference(
        model, patches, [(0, 0), (4, 0), (0, 4)],
        torch.rand(3, 12, 12), patch_size=8, stride=4,
        batch_size=2, warmup=0, repeats=2, device="cpu",
    )
    per_patch = result["model_only_per_patch_latency"]
    assert per_patch["mean_ms"] > 0
    assert per_patch["processed_patches"] == 6
    assert per_patch["patches_per_second"] == per_patch["processed_patches"] / (per_patch["elapsed_ms"] / 1000)
    batch_sizes = result["model_only_batch_latency_by_size"]
    assert set(batch_sizes) == {1, 2}
    assert batch_sizes[1]["samples"] == 2
    assert batch_sizes[2]["samples"] == 2
    assert result["full_image_pipeline_latency"]["patches_per_second"] > 0
