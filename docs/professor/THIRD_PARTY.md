# Attribution and third-party components

This package builds on **Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models**, by Sharut Gupta, Shobhita Sundaram, Chenyu Wang, Stefanie Jegelka and Phillip Isola.

- Paper evaluated: https://arxiv.org/abs/2510.08492v1
- Authors' source: https://github.com/Sharut/Unpaired-Multimodal-Learning/
- Starting commit: `5e91adec3762ad515b6d9b98c723c33a43b0b680`

The local reproduction, audit modules and extensions are additions to that source. Their results should be identified as local measurements.

**No root LICENSE file was present in the source checkout used for this export.** This handoff does not assign a new license to the authors' work. Existing component notices, including `MultiBench/datasets/RTFM/LICENSE`, are retained. Check with the upstream authors about redistribution permission before publishing a public repository or applying a blanket license.

Datasets, pretrained weights and dependency packages retain their own licenses and access conditions. They are downloaded separately. Released few-shot splits are obtained from `linzhiqiu/cross_modal_adaptation` at the revision pinned in `reproduction/assets.py`. DINOv2 and OpenLLaMA revisions are pinned there as well. Read the original model and dataset terms before use or redistribution. Credentialed MIMIC and original ImageNet data are not included.

The prototype idea has related prior work, including the method reference in `reproduction/prototype_trial.json`. The term extension in this package describes our implementation experiment, not a claim of established novelty over the literature.
