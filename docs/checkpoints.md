# Model checkpoints

## Member C group-project High-Resolution Patch U-Net

The handoff artifact is the **group-project `PatchUNet`**. The separate `PaperPatchUNet` reproduction has a different architecture and checkpoint format.

- **Best checkpoint** · `/124040088/patch-unet-code/outputs/patch_unet_baseline_50ep_optimized_v1/best.pt`
- **SHA-256** · `e143ce201aed5e7d873e661f5b35dcfc49219315f7c6c90555e76b5363cd6fb3`, verified before and after benchmarking.
- **Selection** · Epoch 40 of a 50-epoch run, selected by pooled exhaustive full-image DDR validation Dice at 0.5. The continuation checkpoint is the sibling `latest.pt` at epoch 50.
- **Architecture** · [`PatchUNet`](../src/models/patch_unet.py), three RGB input channels, one logit output channel, widths `(16, 32, 64, 128)`, GroupNorm with up to eight groups. Apply sigmoid once to obtain foreground probabilities.
- **Training** · [Optimized continuation trainer](../src/training/train_patch_unet_optimized.py), seed 42, batch size 8, two workers, CUDA, AdamW with learning rate and weight decay both `1e-4`. The BCE coefficient, Dice coefficient, and BCE positive weight were all 1.0. Training used the baseline original-resolution RGB path, no augmentation, 256-pixel patches, stride 128, and balanced DDR train sampling configured for 32 patches per image and a 0.5 positive fraction. The disk patch cache was disabled.
- **Validation configuration** · Patch validation used up to 8,192 samples every five epochs for diagnostics. Exhaustive original-resolution validation ran every five epochs and selected the best checkpoint. Inference used patch size 256, stride 128, batch size 8, and threshold 0.5.
- **Training log** · `/124040088/patch-unet-code/outputs/train_optimized_v1.log`
- **Historical validation report** · `/124040088/patch-unet-code/outputs/patch_unet_valid_region_fov_v2/report.json`. The report records the checkpoint hash and the validation manifest hash. No full-dataset validation was rerun for this handoff.

### DDR manifest provenance

The historical checkout is `/124040088/patch-unet-code`. Both checkouts use the paths below relative to their roots. The historical and current files have identical parsed rows in identical order. SHA-256 values describe the actual bytes in each checkout. The historical train hash identifies the manifest currently at that path in the historical checkout.

| Manifest | Images | Historical checkout SHA-256 | Current checkout SHA-256 |
| --- | ---: | --- | --- |
| `data/splits/ddr/train.csv` | 383 | `ce93a8ad97c53528bf4d6bdab6fa4e8e256dde82f16a0a2b711d43dd2a328786` | `7576ea2a3d0d67ac5eb0d2444b85c2aad617d3ea534bf0110a461deda5b4d645` |
| `data/splits/ddr/valid.csv` | 149 | `81edc8fd5d5585cb80adff1e13d8affb89a780cb363531872b1c90b88126e39f` | `f356c4d1e488faf138d99199386d6b614c898fc1f59e4e9f45112b55d4524343` |

### Existing full-frame DDR validation at 0.5

| Metric | Result |
| --- | ---: |
| Pooled Dice | 0.425844 |
| Pooled IoU | 0.270522 |
| Pooled precision | 0.426040 |
| Pooled recall | 0.425647 |
| One-to-one lesion sensitivity | 0.544601 |
| Unmatched predicted components per image | 10.006711 |

The historical validation report listed above also contains the separate FOV-restricted results and evaluation details.

### TITAN RTX inference benchmark

[Benchmark report](benchmarks/member_c_titan_rtx.json) records the raw timing summaries, environment, checkpoint configuration, and manifest hashes. The benchmark used the existing reference streaming reconstruction, FP32, 256-pixel patches, stride 128, and batch size 8 on DDR validation image `007-2846-100` (1824 × 2736, 294 patches). It used three warmups and ten measured repeats with CUDA synchronization.

| Timing | Mean | p50 | p95 |
| --- | ---: | ---: | ---: |
| Model forward per patch, amortized | 0.889 ms | | |
| Model forward per batch of 8 | 7.107 ms | 7.103 ms | 7.151 ms |
| Full-image reconstruction | 430.688 ms | 430.620 ms | 444.919 ms |

Model forward throughput was 1,124.7 patches/s. Full-image throughput was 682.6 patches/s. Full-image timing starts from a loaded RGB tensor and includes patch extraction, transfers, inference, and overlap merging.

### Integration handoff

Use the checkpoint with the [group-project prediction contract](interfaces.md). A real combined-inference smoke test remains pending the agreed Member B coarse checkpoint and Member D selector entry point and patch budget.
