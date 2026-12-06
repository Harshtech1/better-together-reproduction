# Extension code and scientific interpretation

## Main extension: UML with image prototypes

Implementation: [`reproduction/prototypes.py`](../../reproduction/prototypes.py). Recorded design: [`prototype_trial.json`](../../reproduction/prototype_trial.json). Independent check: [`prototype_audit.py`](../../reproduction/prototype_audit.py).

1. Use the official labeled support images and frozen DINOv2 embeddings.
2. Subtract the support mean from each support and query embedding, then L2-normalize each vector.
3. Average normalized supports within each class and normalize each class prototype.
4. Compute each query's cosine scores against the prototypes.
5. Center the UML scores across classes and normalize their score vector. Do the same for the prototype scores.
6. Add the two score vectors with equal weights and predict the highest-scoring class.

No mixture weight is fitted, no query-set mean is estimated, and no UML parameter is refitted by this readout. The prototype statistics use labeled supports exclusively. UML training uses unpaired image/text data. Inference uses the target image only, just as the underlying image classifier does. The extension changes the decision rule, not the input modalities.

At one shot there are seven readout arms: image-only, image-only plus prototype, matched-projection image-only, matched-projection plus prototype, text-initialized UML, text-initialized UML plus prototype, and prototype alone. The same official support identities and held-out queries are used across arms. The independent audit requires baseline checkpoint predictions to match before accepting the extension evidence.

## Existing evidence

These are prior local results, not results from the machine receiving this ZIP. The original benchmark scores were known before this exploratory extension was designed. Calling the method novel in the literature requires a separate prior-work assessment.

| Evaluation | UML accuracy | Combined accuracy | Difference | Interpretation |
|---|---:|---:|---:|---|
| Original nine-dataset, one-shot pilot | 50.6464% | 51.5623% | +0.9159 pp | Positive average effect, 8/9 datasets improve |
| New supports and reserved queries in the same nine datasets | 51.2516% | 52.2306% | +0.9790 pp | Positive average effect, 7/9 datasets improve |

The recorded criterion required at least **+1 percentage point** and a positive lower bound of a 95% dataset bootstrap interval. The original interval is **[+0.2918, +1.5599] pp**. The reserved-query interval is **[+0.2817, +1.7612] pp**. Both point estimates fall short of the 1-point threshold, so neither satisfies the full criterion. The reserved-query evaluation uses new supports and queries within familiar datasets; it is not evaluation on wholly new datasets.

The original prototype-only control averages 50.8703%, so the combined rule improves on it by 0.6920 points. CLIP and audio transfer do not establish a general improvement; the workbook includes those results and their limits. Report failures alongside positive effects.

Sources included in the package: `reference_results/prototypes/comparisons.csv`, `reference_results/prototypes/datasets.csv`, `reference_results/prototype-holdout/decision.json`, and the Excel workbook. All protocol JSON files and original extension implementations are included for review.

## Other extension implementations

| Experiment | Code and protocol | Requirements |
|---|---|---|
| New supports / reserved queries | `reproduction/prototype_holdout.py`, `prototype_holdout.json`, `holdout_audit.py` | All nine datasets prepared; frozen features and official splits |
| Ridge initialization | `reproduction/projection.py`, `projection_trial.json` | Frozen DINOv2 and text features; matched baseline settings |
| Trimmed text means | `reproduction/vision.py`, `class_means(..., trim=True)` | Included as the `trimmed` one-shot control |
| CLIP prototype transfer | `reproduction/clip_prototypes.py`, `clip_prototype_trial.json` | Matching completed CLIP baseline runs and independent audits |
| Audio prototype transfer | `reproduction/audio_prototypes.py`, `prototype_audio_trial.json` | ESC data, audio models, matching baseline runs and audits |
| Table 1 readout studies | `reproduction/table1_readout.py`, `table1_readout_trial.json`, `oxford_selected_readout_trial.json` | Matching Table 1 encoder checkpoints and feature caches |

## What a professor can conclude

The code implements the baseline workflows and the tested extensions, with explicit splits, validation selection and prediction checks. Some local baseline results are close to the paper, while discrepancies remain. This supports a **partial reproduction and an exploratory extension study**. A one-dataset run verifies that the workflow executes. Recreating the nine-dataset results requires all nine datasets and seeds. Neither packaging the code nor a positive pilot effect establishes full paper reproduction or publishable novelty.
