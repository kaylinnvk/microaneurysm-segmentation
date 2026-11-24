# Common original-resolution evaluation

Use `EvaluationSample` and `evaluate_predictions` from
`src.evaluation.paper_patch_unet`. This API consumes already restored
probabilities from either model. Feed it the original image dimensions from
the source image or annotation. Each image supplies one `[H,W]` or
`[1,H,W]` probability map and one binary annotation. The probability map must
be finite and in [0, 1]. The original dataset target already uses raw
annotation > 0. For raw single-channel annotations, use `decode_annotation`
before evaluation.

For PaperPatchUNet, use the inference result's `original_probabilities`
and its metadata's `crop_box`. For raw-image PatchUNet, use the reconstructed
original-resolution probabilities and omit `crop_box` to indicate full
support. Do the same for the optional original RGB input when the FOV
diagnostic is disabled. This evaluator thresholds once, after restoration,
using probability >= threshold. The default of 0.5 is our choice. The
published Methods specify a fixed threshold without giving its numerical
value. There is no additional sigmoid or patch-level scoring.

Primary metrics cover every original pixel, including zeros outside the
paper crop. The support diagnostic separately reports crop area and the
number and percentage of original GT positives outside it. A threshold of
zero treats exact zeros as positive everywhere under the same comparison
rule. Crop support does not alter this rule.

Pixel metrics use Dice = 2TP / (2TP + FP + FN), IoU = TP / (TP + FP + FN),
precision = TP / (TP + FP), recall = TP / (TP + FN), and
accuracy = (TP + TN) / (TP + FP + TN + FN).
Pooled pixel measures use total TP, FP, TN, and FN for the complete cohort.
Macro measures use each defined per-image value and report mean, median,
population standard deviation and contributing and excluded image counts.
Undefined ratios are NaN, including Dice and IoU when both masks are empty.
JSON represents these as null for standards-compliant serialization. CSV
uses the literal NaN.

Both lesion protocols use 8-connected components after reassembly:

- Any overlap detects each ground-truth lesion that shares at least one
  pixel with a predicted component. Predicted components with zero lesion
  overlap are false positives.
- One-to-one uses maximum-cardinality matching on the overlap graph.
  Unmatched predictions are false positives even if they overlap a lesion
  already assigned to another prediction.

Both report false positives per image over the full cohort. Lesion
sensitivity is undefined if the cohort has no GT lesions. The paper's
contour-centroid coverage diagnostic is a separate protocol and is outside
this implementation. [Paper Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13589343/)

The optional FOV diagnostic uses the existing original-RGB estimate
(uint8 max RGB > 13). It counts pixels inside the estimated region, recomputes
components after restriction, and lists images skipped for empty FOVs.
It has its own scores and false-positive denominator. Full-image outputs
always remain primary.

Optional threshold sensitivity is restricted to DDR validation and reports
both lesion protocols without selecting a threshold. Checkpoint selection
continues to use validation MSE. Historical baseline metrics may differ
because comparison rules, empty-case conventions and lesion matching vary
across earlier evaluators. Reevaluate both models under this common protocol
before directly comparing scores.

`write_evaluation_report` from `src.evaluation.paper_evaluation_reporting`
creates a new directory for JSON aggregates, per-image and lesion CSVs, and
a YAML run configuration. It also writes a threshold CSV when requested.
Pass a checkpoint identifier and, when available, its SHA-256 to the
evaluator for provenance. This API does not open checkpoints or datasets.
