# Paper Patch U-Net training

The standalone entry point is `python -m src.training.train_paper_patch_unet`.
It uses [the paper configuration](../configs/paper_patch_unet.yaml) by default.
Run from the repository root or provide `--data-root`, a root containing
`data/splits/ddr/train.csv`, `data/splits/ddr/valid.csv`, and the image and
mask paths referenced by those manifests. Relative paths in the training YAML
are resolved from the working directory. `--help` lists the configuration
overrides. The repository DDR manifests contain 383 training and 149 validation
images, which yield 3,447 and 1,341 patches respectively.

Both loaders use every 256×256 tile of each 768×768 paper-preprocessed canvas,
with stride 256, no FOV filtering and no augmentation. The training loader
shuffles tiles. Validation follows manifest and grid order. Both retain the
partial final batch and expose image IDs and coordinates. The PatchDataset
coordinate and disk patch caches are disabled. Its existing in-memory reuse
of preprocessed images remains active. Zero workers is the default to avoid
replicating that memory per worker.

Targets are RGB float32 in [0, 1]. The binary annotation populates only green.
PaperPatchUNet already applies sigmoid. MSE is averaged across pixels and all
three RGB channels, with epoch means weighted by batch sample count. The
paper does not specify how MSE is reduced across channels. It mentions
patch-level augmentation without describing its transformations. Disabling
augmentation is a known deviation.

The paper specifies Adam at 1e-4 and a validation-loss plateau scheduler with
a 0.5 factor. The implementation uses Adam betas (0.9, 0.999), epsilon 1e-8,
zero weight decay and AMSGrad disabled. Plateau patience 5 and threshold
zero are implementation choices. Cooldown, minimum learning rate, and epsilon
use the PyTorch defaults of 0, 0, and 1e-8. Early stopping defaults to patience
20 and min_delta 0.0, with a maximum of 200 epochs. min_delta affects stopping
only. The best checkpoint always follows the strict minimum validation MSE,
with the earlier epoch retained on ties. Batch size 4, worker count 0, seed 42,
and automatic CUDA/CPU selection are implementation defaults.

Every invocation creates a fresh run directory inside `output_root`. The run
contains `resolved_config.yaml`, `training_history.csv`, `best_model.pt`, and
`last_checkpoint.pt`. The CSV's learning rate is recorded after the
scheduler step, so it is the rate for the next epoch.

To continue a run, reuse its original YAML and CLI overrides, pass
`--resume PATH/last_checkpoint.pt`, and set `--max-epochs` above the
saved epoch. The continuation creates a new run
directory and carries forward prior history and the best checkpoint. The
resumable checkpoint contains optimizer and scheduler states, stopping state,
Python/NumPy/PyTorch/CUDA RNG states, and the patch shuffle generator state.
Resume validates the effective settings and the training and validation
manifest hashes. It permits changes to the output root and maximum epoch count.
An early-stopped run is terminal. Only load checkpoints from trusted runs.
Reproducibility assumes unchanged source data and the same software and
hardware environment. GPU bitwise reproducibility is not guaranteed.
