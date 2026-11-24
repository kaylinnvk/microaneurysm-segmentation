# Paper Patch U-Net inference

Use `load_paper_model` from `src.inference.paper_patch_inference` to load a
Phase 4 best or last checkpoint, or a plain PaperPatchUNet state dict. Loading
reads the model weights without writing to the checkpoint. The inference
functions also accept a model instance.

- `predict_canvas` consumes a normalized float32 RGB tensor of shape
  `[3,768,768]` and returns a CPU probability tensor of shape `[1,768,768]`.
- `predict_original_from_canvas` accepts that RGB canvas and its paper
  preprocessing metadata. It returns the canvas probabilities, original-size
  CPU probabilities of shape `[1,H,W]`, and the geometry metadata.
- `predict_image` accepts one original Pillow image and uses the existing
  paper transform to obtain the canvas and metadata. The transform's required
  mask input is a blank placeholder. RGB enhancement and localization depend
  only on the image.

All three functions use the same nine non-overlapping tiles and read only the
green probability plane. A batch size of four processes batches of 4, 4 and 1.
An explicit device moves the model to that device. The model is left in
evaluation mode. Outputs remain continuous probabilities.

Restoration removes recorded canvas padding and bilinearly resizes to the
actual in-bounds crop before placing it in the original image. The dimensions
used by the shared inverse determine the effective per-axis scale, including
rounding and rectangular boundary clamps. Pixels outside the crop are
zero-filled because the model made no prediction there. That fill does not
establish that the excluded region was lesion-free.

The unit suite uses synthetic checkpoints and geometry. The real positive-patch
integration test is opt-in through `RUN_PAPER_DDR_INTEGRATION=1` and reads
one DDR training image and its annotation. It checks backward propagation
without an optimizer or an update to model parameters or buffers.
