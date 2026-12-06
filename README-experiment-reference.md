# Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models

**Professor handoff:** [portable GPU run guide](docs/professor/RUN_GUIDE.md), [extension explanation](docs/professor/EXTENSIONS.md), [code map](docs/professor/CODE_MAP.md), and [ZIP/GitHub instructions](docs/professor/SHARING.md). Run `python tools/run_experiment.py prototype_oxford_pets --dry-run` to inspect the starter experiment. Build a clean source ZIP with `python3 tools/build_professor_package.py`.

#### [Project Page](https://unpaired-multimodal.github.io/) | [Paper](https://arxiv.org/pdf/2510.08492) | [Bibtex](#bibtex)

By [Sharut Gupta](https://www.mit.edu/~sharut/)$^{\dagger}$, [Shobhita Sundaram](https://ssundaram21.github.io/)$^{\dagger}$, [Chenyu Wang](https://chenyuwang-monica.github.io/)$^{\dagger}$, [Stefanie Jegelka](https://people.csail.mit.edu/stefje/)$^{\dagger \ddagger}$ and [Phillip Isola](https://web.mit.edu/phillipi/)$^{\dagger}$

$^\dagger$ MIT, $^\ddagger$ TU Munich

---

## Abstract
Traditional multimodal learners find unified representations for tasks like visual question answering, but rely heavily on paired datasets. However, an overlooked yet potentially powerful question is: can one leverage auxiliary *unpaired* multimodal data to directly enhance representation learning in a *target* modality? We introduce **UML**: **U**npaired **M**ultimodal **L**earner, a modality-agnostic training paradigm in which a single model alternately processes inputs from different modalities while sharing parameters across them. This design exploits the assumption that different modalities are projections of a shared underlying reality, allowing the model to benefit from cross-modal structure without requiring explicit pairs. Theoretically, under linear data-generating assumptions, we show that unpaired auxiliary data can yield representations strictly more informative about the data-generating process than unimodal training. Empirically, we show that using unpaired data from auxiliary modalities—such as text, audio, or images—consistently improves downstream performance across diverse unimodal targets such as image and audio. 

![teaser](assets/teaser.jpg)
The key contributions of this work include:
- Introducing UML, a modality-agnostic framework that leverages unpaired data to improve unimodal models. We test it across self-supervised and supervised encoders (CLIP, DINOv2, OpenLLaMA, and others), in both few-shot and full-data regimes, showing consistent gains over a range of image-text benchmarks and extensions to audio.
- Theoretically characterizing, under linear assumptions, the conditions where unpaired data yield strictly more informative representations than unimodal training. Remarkably, the conversion ratio between modalities can fall below one: in certain regimes, a single sample from $Y$ contributes more to modeling $X$ than an additional sample from $X$ itself.
- Quantifying conversion ratios between images and text i.e., how many words is an image worth for training vision models. We also show that unpaired multimodal data systematically widens inter-class margins and aligns modalities in weights.


## Installation and Setup 

### Local reproduction on the NVIDIA GB10

The local entry point is `reproduce.py`. It records configurations, split and feature hashes, held-out scores, and individual seeds under `results/reproduction/`. The checkout used for the comparison is `5e91adec3762ad515b6d9b98c723c33a43b0b680`. The experiment definitions follow the supplied [arXiv v1 paper](https://arxiv.org/html/2510.08492v1).

#### Reproduction plan

1. Pin the authors' source, encoder weights and published splits. Verify archive checksums, disjoint train/validation/test membership and the few-shot image identities.
2. Start with MUStARD and Oxford Pets. Save each candidate, select on validation and compare target-only inference for three seeds with the corresponding row in the paper.
3. Repeat the fixed DINOv2/OpenLLaMA comparison across all nine Table 2 benchmarks at one, two and four shots. Give each dataset equal weight, retain every seed and replay the saved classifiers on test.
4. Run the full validation searches and full-data backbone tuning. Reconstruct Table 1's image-patch and text-token models on their three benchmarks and the other public MultiBench tasks.
5. Evaluate the two proposed initialization changes against matched UML. Record the prespecified endpoints and all results. Reproduce the aligned, audio, exchange-rate and representation analyses with their own controls and assumptions.
6. Track the remaining appendix experiments and data requirements in the coverage table below. Completed measurements appear in the [results report](results/reproduction/report.md).

```bash
cd '/home/harsh_intern/Desktop/Harsh Vardhan/MIT-Multimodel/Unpaired-Multimodal-Learning'
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install 'setuptools==80.10.2' wheel
.venv/bin/python -m pip install --no-build-isolation -r requirements-reproduction.txt
.venv/bin/python reproduce.py prepare splits mustard oxford_pets models
.venv/bin/python reproduce.py multibench --dataset mustard --profile pilot
.venv/bin/python reproduce.py features --dataset oxford_pets
.venv/bin/python reproduce.py vision --dataset oxford_pets --shots 1
.venv/bin/python reproduce.py gaussian
.venv/bin/python reproduce.py provenance
.venv/bin/python reproduce.py report
```

The environment inherits the host's GB10-compatible PyTorch build. Use a CUDA-enabled host process for the real-data commands. The Gaussian experiment defaults to CPU. The project stores frozen weights and downloads under `results/reproduction/downloads/`. CUDA and framework versions are included with each experiment. The installation on this workstation uses PyTorch 2.12.0 with CUDA 13.0.

- **Self-supervised comparisons.** The MUStARD pilot uses a 5-head, 5-layer transformer, latent dimension 40, learnable positions, Adam at 0.0001, batch size 128, 100 epochs, and seeds 0, 1, 2. It uses separate input permutations, released preprocessing and mean pooling, and a visual-only logistic probe. `--profile paper` selects learning rate, latent dimension and curriculum by mean validation accuracy over the seeds. The curriculum defaults to target-first. Use `--profile warmup --warm-modality release-y` for the release's auxiliary-first, inclusive cutoff. MOSI, MOSEI and UR-FUNNY use `--dataset mosi`, `mosei`, and `ur_funny`. An authorized MIMIC-III `MultiBench/data_files/im.pk` enables a held-out ICD-9 task-7 comparison with training-set normalization. The `mimic_legacy` option also records validation accuracy with the original split-wide normalization for comparison to the release's validation proxy.
- **Supervised comparisons.** The default `vision` command runs independent 1-shot splits 1, 2 and 3 with fixed DINOv2-S/14 and OpenLLaMA-3B v2 features. The release maps image embeddings into the text dimension for UML. The matched-projection image-only control measures how much that additional trainable mapping contributes. `--profile pilot` fixes AdamW at 0.001, weight decay 0, batch size 32, learnable scales, and text loss weight 1. `--profile paper` sweeps the Table 5 optimizer grid, auxiliary weights, and averaged or 15-description text batches. Both use 50 warmup steps, cosine scheduling, 12,800 maximum updates, validation every 100 updates, and patience 10. For Table 2 full-data backbone updates, use `reproduce.py finetune --dataset oxford_pets`. A short full-finetuning check goes under `checks/`.
- **Improvement trial.** Trim the least central 20% of descriptions when initializing each class weight. The training data, images, text batches, optimizer, and seeds are matched to ordinary text-initialized UML. The primary endpoint is the nine-dataset 1-shot macro-average. The prespecified criterion is at least +1 percentage point and a positive lower 95% paired dataset-bootstrap bound.
- **Run evidence.** Open `results/reproduction/report.md`, `comparison.csv`, or `per_seed.csv`. Candidate checkpoints and validation records support restarts. The full-data test splits are evaluated after validation selection. Inherited MUStARD visual normalization uses each split's features, and the clinical held-out protocol estimates its normalization from training patients. Run `.venv/bin/python -m unittest discover -s tests -v` for protocol checks.

To run the public vision comparison across the nine Table 2 datasets:

```bash
.venv/bin/python -u reproduce.py vision-suite --prepare --shots 1 2 4 \
  --datasets oxford_pets dtd caltech101 oxford_flowers ucf101 fgvc_aircraft stanford_cars food101 sun397
```

The original installation and usage instructions follow below.

### Resuming after closing the editor

The local user services keep running across a VS Code restart while the workstation and user session are running. Check the sweep and the sequential benchmark queue from the repository root.

```bash
systemctl --user status better-together-mustard better-together-benchmarks --no-pager
.venv/bin/python reproduce.py status
tail -n 12 results/reproduction/mustard-paper.log
cat results/reproduction/queue/status.json
tail -n 12 results/reproduction/queue/vision-pilots.log
```

After a workstation restart, the following command restores unfinished services. It checks running units and completion records before launching work. The MUStARD source archive identifies the version used for the first 55 fits. An interrupted MUStARD fit restarts from its seed's initialization. The queue verifies completed visual reports and compatible cached features before training. SUN397 download bytes persist in `SUN397.tar.gz.part` until its original checksum validates.

```bash
.venv/bin/python reproduce.py resume
```

On a shared GB10, `reproduce.py resume --staged` gives the Oxford Pets learning-rate search first use of the accelerator. One CPU worker advances the shift and ESC comparisons. After the selected Oxford models have been scored, a single accelerator worker resumes the other benchmarks. Each staged command records its exit status and log. Large shift feature extractions save eight native batches at a time. `reproduce.py audit-shift-checkpoints` compares real ImageNetV2 feature vectors before and after restoring a saved batch. [Staged run records](results/reproduction/queue/staged-recovery) · [Shift comparisons](results/reproduction/imagenet-shifts.md)

The one-shot Oxford Pets validation grid takes the GPU slot released by the projection trial. It covers 1,587 seeded candidate configurations across the five comparisons. When it finishes, the `fewshot-grids` service uses that slot for the nine public validation grids, starting with DTD. It shares the per-dataset lock and saved checkpoints with the public-table queue, so both can resume the same grids. The `ssl` queue begins when the MUStARD grid releases its slot.

The public-table service starts the MOSI, UR-FUNNY and MOSEI validation searches when the SUN397 batch-ratio comparisons finish. This lets the Table 1 searches run alongside full-backbone image training. The [project progress table](results/reproduction/report.md#project-progress) and `reproduce.py status` count each separately.

`reproduce.py pair-affect-table1 --datasets mosi ur_funny --profiles pilot` replays the six selected checkpoints per dataset and records each original test segment. MOSI includes paired intervals from resampling whole source videos. UR-FUNNY records the original utterance IDs. With `--wait`, the command scores each requested dataset and profile as soon as its three-seed report is available. [Paired Table 1 evidence](results/reproduction/report.md#table-1-paired-accuracy-differences-on-the-same-held-out-items)

`reproduce.py affect-table1-arm --dataset mosi --method unimodal --profile paper` evaluates one completed arm while the other trains. It records the validation choice before scoring any test segments. `reproduce.py audit-mosei-splits` checks each released segment against the CMU authors’ original recording lists. The per-seed diagnostics report both class recalls and balanced accuracy. [CMU-MOSI validation and results](results/reproduction/table1-paired/mosi/identified-arm/paper/unimodal) · [CMU-MOSEI split counts](results/reproduction/table1-paired/mosei/source-splits/split-counts.csv) · [CMU-MOSEI class counts](results/reproduction/table1-paired/mosei/identified-arm/pilot/unimodal/class-diagnostics/per-seed.csv)

The three-seed CMU-MOSI, UR-FUNNY and CMU-MOSEI training commands save model, optimizer and random-generator states every five epochs. The archived trainer still selects each winner on validation. `reproduce.py audit-multibench-resume` interrupts both methods on real CMU-MOSI examples, restores their states and compares all weights, losses, visual features, validation scores and held-out decisions with uninterrupted runs. [GB10 replay](results/reproduction/checks/multibench-resume/cuda/summary.json) · [CPU replay](results/reproduction/checks/multibench-resume/cpu/summary.json)

`reproduce.py mustard-selection --download` joins the 690 MultiBench IDs and labels to the original MUStARD annotations and scores three definitions of a validation winner. It retains the released visual readout and all 180 original candidate fits. Per-run records give each winner, exact ties and decisions on the 138 test clips. The show and speaker intervals retain all clips from each sampled group. [MUStARD annotations](https://github.com/soujanyaporia/MUStARD/blob/b34b5134beeec42a36cdac79330637de9cc9894e/data/sarcasm_data.json)

`reproduce.py mustard-cpu-replay` compares CPU inference with the six original CUDA checkpoint results on the same clips. It uses the saved CUDA features and logistic classifiers to measure the effect of moving the encoder and refitting the classifier separately. [Per-run CPU and CUDA decisions](results/reproduction/table1-paired/mustard/selection/cpu-replay/per-run.csv)

`reproduce.py table1-readout --vision-profile lr-grid` applies the same Oxford Pets visual classifier and equal blend weights to the validation-selected Table 1 models. `reproduce.py follow-oxford-readout` runs this comparison and its independent CPU replay when the full paired grid report is ready. [Recorded comparison](reproduction/oxford_selected_readout_trial.json)

`reproduce.py oxford-breed-evidence --download` checks all 7,349 local Oxford Pets IDs and breed labels against the authors’ annotations. It groups the held-out predictions from each of the three seeds by breed and species for the published arms, the controlled visual readout, and its image-only comparisons. [Per-breed decisions](results/reproduction/table1-readout/oxford_pets/breeds/per-breed.csv) · [Error changes](results/reproduction/table1-readout/oxford_pets/breeds/error-transitions.csv)

`reproduce.py oxford-patch-pooling` tests whether the class token’s contribution to the mean readout changes the fixed Table 1 result. It refits the training-only probe at both poolings for the six original encoders, checks the original predictions, and verifies the spatial-token means against direct forward passes. [Pooling comparisons](results/reproduction/table1-readout/oxford_pets/patch-pooling/comparison.csv)

The MultiBench search saves a per-seed failure record if the logistic probe encounters non-finite learned embeddings. It evaluates all remaining seeds and candidates, then selects among configurations with finite validation scores for every requested seed. On this checkout the search uses the archived trainer for the existing fits. Running `resume` retries an interrupted public search alongside the rest of the queue.

The `additional-shots` service runs the nine 8-shot, 16-shot and full-data frozen-probe comparisons using their existing image and text caches. The public-table queue reuses those reports when it reaches each dataset. The per-dataset comparisons use Table 17 for the few-shot rows and Table 12 for full-data probes.

After the fixed runs, `appendix-probe-grids` runs the published validation search at each of those three training sizes. Each dataset and size has a separate checkpoint replay. The nine-dataset averages use the matching nine paper columns. [Fixed-setting averages](results/reproduction/appendix_frozen_macro.csv)

For the alternate image encoders, run `.venv/bin/python reproduce.py backbone-probes --dataset oxford_pets --backbone dinov2_b14`. The `backbone-probes` queue takes the compute slot after `additional-shots`. It covers DINOv2-B/14, DINO-B/16, DINO-B/8 and DINOv2-L/14 at all five shot counts and with the full training split. Weight revisions and checksums are pinned. The B/14 extractor can pool existing patch-token caches and checks its output against the native encoder on actual images. Each local result is paired with a dataset cell from the supplied paper. [Appendix table values](reproduction/backbone_reference.csv)

The `paper-checks` service replays each completed public MultiBench and few-shot validation search as its report arrives. It refits the MultiBench target-only probes and verifies the few-shot validation winners and held-out predictions. A checksum ties each replay to the report it verified. To verify all currently available reports once, run `.venv/bin/python reproduce.py audit-paper-results`.

After the MUStARD grid, `.venv/bin/python reproduce.py check-curriculum` compares visual-first and text-first warmup at the selected learning rate, width and duration. It reuses the original runner and three seeds and scores both arms on validation. The report also shows how each MultiBench selection changes when one training seed is omitted.

Run `.venv/bin/python reproduce.py check-pooling` to investigate the MUStARD discrepancy using the 180 saved encoders. The primary comparison keeps the six original selected checkpoints and changes which time steps enter the visual embedding mean. A second comparison selects encoders again on validation with observed-frame pooling. The report links the protocol, per-seed scores and predictions on the 138 test clips.

Run `.venv/bin/python reproduce.py audit-table2` to verify every published-split pilot's held-out count from its saved classifier tensors. It checks input identities and sample splits, then writes per-checkpoint prediction and weight hashes under `results/reproduction/checks/table2/`. The full nine-dataset, three-shot-count audit covers 297 selected checkpoints.

Use `.venv/bin/python reproduce.py audit-multibench --dataset mustard` after selecting a MultiBench model. It reloads the exact source and saved encoders, refits each target-only logistic probe on training data, and replays the held-out predictions. The CSV records the probe's actual solver iterations and convergence warnings.

The Appendix F.1 command is `.venv/bin/python reproduce.py neurons`. It exports every neuron's correlation by epoch, split, label group and seed. The Appendix E.13.3 command is `.venv/bin/python reproduce.py audio --subsets 19 27 --shots 1 2 4`. It compares audio-only and text-initialized audio-plus-text on five official folds and three optimizer seeds. It uses the published ImageNet class names and ESC-50 audio. ImageNet photographs are a separate input for the image arms.

For the ten neurons actually drawn in Figures 10, 11 and 40, run `env OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 .venv/bin/python reproduce.py neuron-figures`. It reuses or generates a three-seed CPU baseline, retrains those seeds, retains paired activations for all 687 usable clips, and reconstructs the saved validation and test correlations. The comparison covers training, validation, test and pooled clips and both possible alignments of the published epoch index. It also shuffles text within each test label to measure alignment attributable to the clip pairing. Regenerate the numerical reference with `.venv/bin/python -m reproduction.neuron_reference PAPER.pdf OUTPUT.csv`. [Published curves and bars](reproduction/neuron_figure_reference.csv) · [Control design](reproduction/neuron_control_protocol.json)

The Figure 6 audio reconstruction runs with `.venv/bin/python reproduce.py audio --encoder openllama --device cpu --text-device cuda`. It uses the same 2,000 frozen acoustic recordings and 810 public CuPL descriptions for the 27 ImageNet classes. The target-only baseline and two shared-head variants share their acoustic batches. The fixed pilot compares both UML initialization choices against the paper's single audio-plus-text bar. Each fold records its training, validation and test filenames.

`reproduce.py esc-dino-inputs --source supplemental` prepares the DINOv2-S/14 photo rosters for the image-auxiliary arm of Figure 6 and the image-target comparisons in Figure 36. `reproduce.py esc-dino --source supplemental` trains the shared heads with the original AudioCLIP recordings and OpenLLaMA descriptions. It checks the fifteen original audio-only checkpoints at each shot count and subset. Each target reports the random and auxiliary-initialized heads. To use the authors’ original photo splits, run the inputs command with `--source imagenet --imagenet-root /path/to/imagenet` and the training command with `--source imagenet`. [Photos, folds, paper bars and measured accuracies](results/reproduction/esc-dino.md)

For the two Table 25 arms using ESC-50 audio and text, `.venv/bin/python reproduce.py audit-audio` rebuilds folds from the original 2,000 recording filenames, replays validation, and scores the selected checkpoints. The `audio-grid` service repeats the comparison over four learning rates and three weight decays. [Published Table 25](https://arxiv.org/pdf/2510.08492v1#page=55)

For the image arms of Tables 25 and 26, two independent public RN50 releases identify the same 50,000 ImageNet evaluation images. The encoder and the official train, validation and test partitions are preserved. TARP supplies 1,900 distinct labeled training or validation photographs in the 27 ESC classes. Its six caches cover 113 of the 1,890 image occurrences requested across the five original splits and three shot counts. For each missing example, the runner samples a distinct replacement from the same class and original partition. Each source photograph contributes one vector after averaging its ten augmented views. The release's class-name head scored 26,007/50,000 on EZPC test embeddings and 5/4,096 with the supplied training labels in a seeded sample. The aligned experiments use the TARP training labels. [Source revisions and checksums](reproduction/imagenet_embedding_sources.json) · [Benchmark filenames](results/reproduction/imagenet-esc/inputs) · [EZPC embeddings](https://huggingface.co/datasets/oonat/ezpc-embeddings) · [TARP feature caches](https://github.com/tjx321/TARP)

```bash
.venv/bin/python reproduce.py imagenet-esc-inputs --download
.venv/bin/python reproduce.py esc-transfer-to-images
.venv/bin/python reproduce.py esc-three-modal --targets image audio --profiles pilot paper
.venv/bin/python reproduce.py audit-esc-three-modal
.venv/bin/python reproduce.py esc-select-pairs
.venv/bin/python reproduce.py esc-figure-reference
.venv/bin/python reproduce.py esc-imagenetv2 --download
```

The pair-selection analysis uses only target validation to choose between adding text and adding the other sensor. A tie gives each pair half weight. It resamples shared classes together across both ESC subsets and all three shot counts. The unaligned Figures 6 and 36 have a separate double-precision checkpoint replay through `reproduce.py audit-esc-dino`. [Validation choices and gains](results/reproduction/imagenet-esc/validation-selected-pair) · [Unaligned photo and audio results](results/reproduction/esc-dino.md)

The bidirectional comparison pairs changes within the same semantic class and shot condition across both figures. It includes every random-initialized head in the fixed study and the corresponding bars from the paper. [Six-setting estimates](results/reproduction/imagenet-esc/unaligned-dino/supplemental/direction/pilot/comparison.csv) · [Audio and image transfer figure](results/reproduction/imagenet-esc/unaligned-dino/supplemental/direction/pilot/other-sensor.png)

The zero-image-training comparison applies 180 existing Table 25 heads to both releases of the held-out image features. The three-modality experiment trains each target-only, other-sensor, text and combined head using five target splits and three optimizer seeds. The two audio controls reuse their audited original checkpoints. Each trained comparison saves filenames, selections, weights and held-out predictions. The separate audit replays the chosen validation and test decisions, compares the two feature releases, and tests the previously fixed prototype blend against each three-modality baseline. [Per-run transfer evidence](results/reproduction/imagenet-esc/audio-to-image/per-run.csv) · [Three-modality checkpoint replays](results/reproduction/imagenet-esc/checks) · [Readout protocol](reproduction/esc_image_readout_protocol.json)

The figure check recovers all 36 printed relative improvements in Figures 36–38 from the PDF rectangles. The 24 aligned gains in Figures 37–38 also agree with Tables 25–26. The ImageNetV2 holdout applies the same selected image heads to the 270 matched-frequency photographs in the ESC-27 classes, including 190 in ESC-19. Each filename, JPEG checksum, predicted class and parent checkpoint is preserved. These heads use RN50 and ESC labels. The paper’s Figure 5 uses DINOv2 and the full 1,000-class ImageNet label space. [Vector measurements](results/reproduction/imagenet-esc/figures/paper.csv) · [External test evidence](results/reproduction/imagenet-esc/imagenetv2) · [ImageNetV2 authors’ release](https://huggingface.co/datasets/vaishaal/ImageNetV2)

For the controlled one-shot ESC-27 comparison, run `.venv/bin/python reproduce.py esc-initialization-trial --download` after the fixed image heads and their ImageNetV2 evaluation. Each treatment uses the same three input modalities, update schedule, optimizer seed, image support and validation rule as its baseline. Only the initial classifier weights change from an audio-and-text average to class-name text alone. The runner first requires exact baseline weight equality across fifteen independent retrainings. The trial records the design before scoring ImageNet-Sketch and reports class-weighted accuracy, pooled image accuracy and paired class intervals. The earlier ImageNet and ImageNetV2 baseline results informed the design. [Registered protocol](reproduction/esc_initialization_trial.json) · [Training pairs](results/reproduction/imagenet-esc/initialization-trial/models.csv) · [ImageNet-Sketch authors’ release](https://github.com/HaohanWang/ImageNet-Sketch)

An independent double-precision replay runs after the trial. Run `.venv/bin/python reproduce.py audit-esc-initialization` to repeat it using the saved checkpoints. It checks every fitted decision, evaluates the initial class weights before the first update, and recomputes the sketch comparisons after grouping byte-identical files and excluding ambiguous labels. [Paired comparisons](results/reproduction/imagenet-esc/initialization-trial/audit/contrasts.csv) · [Accuracy and intervals](results/reproduction/imagenet-esc/initialization-trial/audit/comparison.png)

Run `.venv/bin/python reproduce.py esc-initialization-grid` for the subsequent optimizer sensitivity analysis. Each of the fifteen support-fold and seed pairs selects the first highest-validation checkpoint from twelve settings for each method. The comparison shares the published-grid Table 26 checkpoints and repeats evaluation on the three previously scored test sets. `audit-esc-initialization-grid` replays the selected classifiers in double precision, independently recomputes the paired intervals, and repeats the sketch analysis with distinct, unambiguously labeled files. [Design and optimizer settings](results/reproduction/imagenet-esc/initialization-trial/validation-grid/design.json) · [Fixed and validation-selected gains](results/reproduction/imagenet-esc/initialization-trial/validation-grid/audit/comparison.png)

The 1,000-class ImageNet row in Table 23 uses the authors’ official few-shot splits for three seeds and an inferred mapping from filenames to rows in a public ViT-B/16 release. Its training images were cropped to 256 pixels before encoder preprocessing. We keep the released unit norms and normalize the corresponding 30,000 CuPL text embeddings. Three independent eight-shot TARP samples check the filename mapping. The two evaluation releases contain all 50,000 original test images. For each completed setting, `reproduce.py report` verifies each seed’s test counts and computes paired accuracy differences by resampling classes. It also scores the selected caption initialization before any image or text updates. The native normalization report gives the ten-dataset mean once all ten have unit-normalized features. [Source manifest](reproduction/imagenet_vit_sources.json) · [Named-anchor checks](results/reproduction/imagenet-vitb16/inputs/anchors.csv) · [Paired decisions and initialization control](results/reproduction/imagenet-vitb16/table23/pilot/1shot/paired)

```bash
.venv/bin/python reproduce.py imagenet-vit-inputs --download
.venv/bin/python reproduce.py imagenet-vit-text
.venv/bin/python reproduce.py imagenet-vit-table23 --profiles pilot paper
```

`.venv/bin/python reproduce.py imagenet-rn50-correspondence` checks whether the two encoders can identify additional original ESC training photographs. It fits an embedding map on 973 other classes and searches all 1,281,167 shuffled RN50 training rows without class labels. The direct check uses 1,900 named images from the 27 ESC classes. The report gives agreement both before and after filtering for confidence, and lists each proposed filename assignment. [Search design](results/reproduction/imagenet-esc/rn50-correspondence/design.json) · [Named checks and requested images](results/reproduction/imagenet-esc/rn50-correspondence)

For Table 22, run the following commands after preparing the public RN50 releases and ImageNet caption roster above. The 1,000-class study uses the named TARP support, averages ten augmented views per image, retains each available original example, and fills missing examples from the same original class and train or validation partition. The per-occurrence CSV records both filenames. Training uses the RN50 encoder and scoring uses all 50,000 original evaluation photographs. The caption-only control keeps the class mean of the 30 original CuPL descriptions. [Support overlap](results/reproduction/imagenet-rn50/inputs/overlap.csv) · [Table 22 comparisons](results/reproduction/imagenet-table22.md)

```bash
.venv/bin/python reproduce.py imagenet-rn50-inputs
.venv/bin/python reproduce.py imagenet-rn50-text
.venv/bin/python reproduce.py imagenet-rn50-table22 --profiles pilot paper --device cuda
```

Figures 5 and 12–15 show DINOv2-S/14 classifiers under four test-time distribution shifts. The vector PDF provides 70 source and target accuracies. To reproduce the transcription, run `.venv/bin/python -m reproduction.shift_reference "../Stronger Unimodal Models.pdf" reproduction/shift_figure_reference.csv`. The CLIP sensitivity transfers the original Table 22 and 23 winners to the four complete author releases. `shift-study` extracts all images, verifies model and archive hashes, and scores both unrestricted and benchmark label spaces. `shift-caption-prior` measures each fixed-setting initializer before training. [Published bars and complete-domain comparisons](results/reproduction/imagenet-shifts.md)

`reproduce.py follow-shift-grids --wait` transfers newly completed ImageNet validation searches as each target’s image features become available. It also scores the caption-only prior once all five fixed-setting cohorts for an encoder and target have finished.

For Figure 7, `reproduce.py bert-vision-inputs --source imagenet --imagenet-root /path/to/ILSVRC2012` indexes the released full train, validation and test filenames. The public sensitivity uses `--source supplemental` and holds out all 10,000 matched-frequency ImageNetV2 photographs. `reproduce.py bert-vision --source supplemental --check-update --microbatch 1` verifies the pretrained and random 24-layer stacks, matched image-side initialization, patch ordering, and a real frozen-backbone gradient step. Omit `--check-update` to train. Each pair of schedules shares the checkpoint at update 2,000 and evaluates at update 3,000. The final budget and optimizer are reconstruction choices. [Figure 7 reference and local evidence](results/reproduction/bert-vision.md)

For the DINOv2 comparison with an authorized local ILSVRC training set, pass the directory containing `train/<synset>/<filename>` to `shift-dino-support --source imagenet --imagenet-root`. The command reads only the named training and validation examples for the requested shot counts. `imagenet-llama-text` prepares the 30,000 original CuPL captions with OpenLLaMA-3B. `shift-dino-fit` uses these features and the selected support directory, and `shift-dino-evaluate` applies the source-validation winners to each domain prepared with `shift-features --encoder dinov2_small`. A separate one-shot sensitivity uses the Threshold0.7 and TopImages releases. It removes the matched-frequency test candidates, the authors' known near duplicates, and exact matches to all four target archives before constructing its three source splits. [Source and test protocols](results/reproduction/imagenet-shifts.md)

The higher-shot ImageNet comparison runs through `reproduce.py shift-dino-budgets`. It trains on exactly two, four or eight distinct photos per class, gives the three source seeds a common held-out ImageNetV2 set at each shot count, and retains every test image in ImageNet-A, ImageNet-R and ImageNet-Sketch. The preparation records every photo reserved for training or validation and every class for which four validation images exceed the available budget. [Registered design](reproduction/shift_budget_protocol.json) · [Per-class rosters and counts](results/reproduction/imagenet-shifts/dino/supplemental-budgets/plan)

`reproduce.py audit-shift-budgets` compares one, two, four and eight shots on the same archive images across every budget and seed. The image-only comparison retains 7,599 ImageNetV2 images and every image from the other three domains. [Common held-out comparisons](results/reproduction/imagenet-shifts/dino/supplemental-budgets/common-test/pilot/comparison.csv)

The original ESC-27 initialization trial also has an exploratory transfer to ImageNet-A and ImageNet-R. The primary analysis keeps all 27 classifier outputs while measuring the four represented classes in each target. Run `reproduce.py esc-shift-transfer` and `reproduce.py audit-esc-shift-transfer` to regenerate the fixed-setting and validation-selected comparisons from the archived heads. [Class scores](results/reproduction/imagenet-esc/initialization-trial/additional-domains/per-class.csv) · [Five-domain comparison](results/reproduction/imagenet-esc/initialization-trial/additional-domains/audit/five-domains.png)

The original one-shot Oxford Pets checkpoints also support a direct check of this archive convention. Run `.venv/bin/python reproduce.py oxford-vit-normalization` to refit all nine raw baselines on the GB10 and repeat the fits after unit-normalizing each original image and text vector. The paper’s Table 1 self-supervised Oxford comparison uses a different model. [Normalization design](results/reproduction/imagenet-vitb16/oxford-normalization/design.json)

Run `.venv/bin/python reproduce.py oxford-normalization-components` for the subsequent two-by-two test of image and caption normalization. It replays the raw and jointly normalized endpoints, fits both intermediate conditions, and checks the effect of changing only the test image scale for each frozen head. [Paired effects](results/reproduction/imagenet-vitb16/oxford-normalization/components/contrasts.csv)

`.venv/bin/python reproduce.py native-clip-normalization` applies the same change across both CLIP encoders and five shot counts on the nine public benchmarks. The primary comparison fixes one shot and ordinary UML on the eight datasets held aside after the Oxford finding. It measures the change in mean absolute gap from the paper for each encoder, with equal weight per dataset. [Held-aside design](results/reproduction/native-clip-normalization/design.json) · [Completed cohorts](results/reproduction/native-clip-normalization.md)

`.venv/bin/python reproduce.py native-normalization-grid` repeats the original 378-candidate validation search with unit-normalized features. It defaults to one-shot Oxford Pets and both CLIP encoders, and also accepts other completed raw grids using `--datasets`, `--encoders` and `--shots`. Each arm chooses its own best validation setting and is scored on the same photographs as its archived raw counterpart. `follow-native-normalization-grids --wait` runs the paired comparison as each original search finishes. [Search designs and candidate evidence](results/reproduction/native-clip-normalization/validation-grid)

For the Table 1 patch and token experiments, run `.venv/bin/python reproduce.py prepare ssl_models` and `.venv/bin/python reproduce.py ssl-vision --dataset oxford_pets`. The other datasets are `dtd` and `ucf101`. The DINOv2-B/14 cache includes all 257 visual tokens at 224 pixels. OpenLLaMA tokens use their actual lengths. A 4-layer, 4-head causal transformer projects both streams to width 256 and predicts their next embeddings. A logistic classifier sees only the mean visual representation. The default uses Adam at 0.0001 for 100 epochs and seeds 0, 1 and 2. These optimizer settings are reconstruction choices. An `lr-grid` profile selects among 0.0001, 0.001 and 0.01 on validation. Patch extraction saves its row position, and training checkpoints weights, optimizer and random-number states every five epochs.

The `ssl-audit` service verifies each completed three-seed arm directly from its frozen patch tokens, saved transformer and logistic readout. To replay the Oxford Pets image-only arm, use `.venv/bin/python reproduce.py audit-ssl --datasets oxford_pets --methods unimodal`.

For Section E.4, `.venv/bin/python reproduce.py ratio --dataset oxford_pets` trains on all 30 image/caption budgets and fits the two slopes to target-only test accuracies. For Section F.3, `.venv/bin/python reproduce.py geometry --dataset sun397` reads saved probes from the 1-, 2- and 4-shot runs. It reports geometric margins, clustering indices, and text-prototype inner products with their coordinate spaces and splits.

Use `ratio --dataset oxford_pets --encoder clip_rn50 --feature-device cuda --device cpu` for Figure 8 with aligned features. The Oxford plots use 0–5 captions. For the eight appendix datasets, `reproduce.py appendix-ratio --figure 27` and the other figure numbers from 16 to 31 cover each actual plotted range of 0–15 or 0–16 captions. This replays the three original seeds at every shared lower budget, then fits the added budgets using the original optimizer and nested caption order. The `appendix-ratios` service stores per-image evidence at each caption count. Regenerate the appendix reference with `.venv/bin/python -m reproduction.ratio_reference PAPER.pdf OUTPUT.csv --appendix`. The fit records an undefined exchange rate when either slope is nonpositive. [All 1,320 appendix coordinates](reproduction/ratio_appendix_reference.csv)

Figures 8 and 9 do not specify how class weights start. The first reconstruction initializes them from selected captions. A follow-up adds `--head random` and uses the same nested inputs, seeds and validation sets. Both Oxford Pets estimates are reported with the fitted slopes and R².

The second improvement experiment runs with `.venv/bin/python reproduce.py projection-trial`. Both arms use the same text initialization. The trial uses a ridge update on training class means to initialize the image projection. The fixed formula, the held-out Food101 and SUN397 criterion, and the exploratory status of the other seven comparisons are recorded in [the trial protocol](reproduction/projection_trial.json). Each candidate saves its target-only predictions. Running `.venv/bin/python reproduce.py report` updates the improvement comparisons.

Run `.venv/bin/python reproduce.py prototype-trial` to combine the saved text-initialized UML classifier with image class prototypes fitted on its official support images. The prototype alone and the same combination with an image-only classifier provide controls. The primary endpoint uses the nine one-shot pilots. The two- and four-shot comparisons use the same rule. For a completed validation search, use `--profile paper --datasets oxford_pets --shots 1`. [Fixed trial protocol](reproduction/prototype_trial.json)

Run `.venv/bin/python reproduce.py prototype-holdout --prepare-only` to save the nine new one-shot splits under `results/reproduction/prototype-holdout/splits`. The trial removes the original one-shot supports and reserves a fifth of the remaining training images in each class for evaluation. Each of the three seeds gets one distinct support per class and uses its official validation images. Running `.venv/bin/python reproduce.py prototype-holdout` trains the three classifiers, scores all seven readouts and independently replays every prediction. Use `--audit-only` to replay saved results. [Prespecified holdout protocol](reproduction/prototype_holdout.json)

For Tables 22–23, `.venv/bin/python reproduce.py aligned-vision --datasets oxford_pets --encoders clip_rn50 clip_vit_b16 --shots 1 2 4 8 16` uses the original OpenAI checkpoints and the official image splits. The fixed-configuration pilot uses the release's CLIP linear probe with 32 images per batch, fixed logit scaling, and patience five. The `paper` profile also searches the optimizer and text-loss settings on validation. The 2-shot RN50 experiments on Oxford Pets, DTD and Oxford Flowers save the three Appendix F.2 decision-boundary planes for every seed. Axis 2 uses class means from training images. Each panel labels conditional two-class test accuracy. Per-seed full-dataset top-1 accuracy is recorded alongside it. The public aligned queue covers nine datasets. The published ten-dataset average includes ImageNet.

Run `.venv/bin/python reproduce.py audit-clip-fewshot --resume` to replay the validation candidates and held-out predictions for both encoders, nine datasets, five shot counts and three seeds. The replay checks the weights, class labels and support paths. Test predictions use each training run's original device. Disagreements with a second CPU replay of GB10 checkpoints have their own per-image file. The comparison averages the published and local scores over the same nine datasets. [Dataset means and checkpoint evidence](results/reproduction/tables/clip-fewshot-replayed.csv)

For Figures 41–43, `.venv/bin/python reproduce.py decision-figures` compares all fifteen JPEGs embedded in the paper with the public images. The four illustrated training photos identify the closest official seed. For Oxford Pets, one seed-1 Abyssinian is exchanged for the illustrated training photo, keeping all other supports and the validation set fixed. Both heads then repeat model selection. The report gives predictions on the illustrated test photo in the two-class and full label spaces, and three-seed results on every held-out image of the two classes. Use `--profile paper` after the validation searches. Regenerate the image mapping from the v1 PDF with `.venv/bin/python -m reproduction.decision_reference PAPER.pdf OUTPUT.csv`. [Published photos and decisions](reproduction/decision_figure_reference.csv) · [Support design](reproduction/decision_support_protocol.json)

The aligned-CLIP transfer runs with `.venv/bin/python reproduce.py clip-prototypes` after the one-shot audit. It adds the fixed support-prototype readout to the same three original CLIP heads on all nine datasets and both encoders. Each held-out prediction for the three original heads must match its independent replay. The primary contrast averages both encoders within a dataset before resampling the nine datasets. Use `audit-clip-prototypes` for an independent NumPy float64 reconstruction with per-image score margins for every precision-dependent decision. [Recorded protocol](reproduction/clip_prototype_trial.json)

In the main frozen-probe comparison, the release samples one batch from each stream and adds the two losses in one optimizer step. Appendix E.11 describes alternating batches. `.venv/bin/python reproduce.py batch-ratio --shots 1 2 4 8 16` implements a separate optimizer step for each modality batch on SUN397 at text-to-image ratios of 0.25, 0.5, 1, 2 and 4. Each candidate stores its selected counts for both kinds of update. The comparison CSV includes all the reported Table 27 cells.

### Empirical coverage and remaining work

For the Oxford Pets image-to-word exchange rates in Figures 8 and 9, run `.venv/bin/python reproduce.py ratio-figures` after the four Oxford `ratio` grids. It rebuilds the nested supports and captions, replays the classifiers on every held-out image, and fits the slope ratio across all budgets and across positive caption counts. Generate the color bands from page 11 with `.venv/bin/python -m reproduction.ratio_reference PAPER.pdf OUTPUT.csv`. [Published accuracy bands](reproduction/ratio_figure_reference.csv)

For a paired Table 1 comparison of MUStARD and Oxford Pets, run `.venv/bin/python reproduce.py pair-table1`. Per-item predictions reproduce the independent checkpoint hashes. The interval resamples held-out clips or images, keeping the two models and all three seeds together within each item.

The `table1-readout` experiment fits one logistic classifier on the original visual input using the existing training labels and averages its probabilities with the original Table 1 classifier. Oxford Pets is the primary test. MUStARD uses the same fixed blend. The trial also scores the raw classifier alone and a blend with the target-only classifier. `table1-readout --audit-only` reconstructs every probability on the CPU and checks all original held-out decisions. [Registered settings and criterion](reproduction/table1_readout_trial.json) · [Per-seed results and paired intervals](results/reproduction/table1-readout)

The `audit-inputs` command checks the printed v1 Appendix B against the training inputs. `--parts table3` compares all nine available image datasets with the published split sizes and hashes every image file. `--parts table4` resolves the twenty illustrated Oxford Pets captions against the released strings and embeds their printed wording with OpenLLaMA. `--parts table1` compares exact visual inputs across partitions and recomputes the readout gain on distinct held-out inputs. It uses the actual normalized center crop for Oxford Pets and the unpadded visual sequence for MUStARD. [Input and caption evidence](results/reproduction/appendix-inputs)

Run `table21-duplicates` to measure the effect of exact file duplication on the full-data CLIP comparison. It checks the duplicate Stanford Cars images against the original ZIP members and replays every available Table 21 checkpoint. The sensitivity test drops test files seen during training or validation, removes conflicting-label groups, and keeps one copy of other repeated test files. Each seed retains its original training and checkpoint selection. [Official and distinct-file gains](results/reproduction/appendix-inputs/duplicates)

For the Table 1 Oxford Pets learning-rate sensitivity, `ssl-vision --dataset oxford_pets --profile lr-grid` compares 0.0001, 0.001 and 0.01, reusing the original six fits at 0.0001. Follow with `audit-ssl --datasets oxford_pets --profile lr-grid` and `pair-table1 --datasets oxford_pets --vision-profile lr-grid`. The `oxford-ssl-grid` service runs these commands sequentially and writes the paired predictions under `table1-paired/oxford_pets/lr-grid`.

The three pretraining rates follow the MultiBench range in Appendix B.4.1. The standard vision–text subsection also refers to the linear-probe grid in Table 5. `reproduce.py oxford-table5-head` applies that 24-setting AdamW grid to the stored visual outputs of each of the six fixed encoders. It selects one setting per arm using validation scores across three seeds and compares the result with the original logistic readouts. [Downstream head protocol](reproduction/oxford_table5_head.json)

Each method selects the highest mean validation accuracy among rates with a finite result for every seed. A divergent fit retains its trained checkpoint, affected training and validation counts, and hashes. `reproduce.py oxford-identified-arm --method unimodal` records the winning rate as soon as the available validation scores determine it, replays the original and independent classifiers, and pairs its decisions with the fixed learning rate. Use `--method uml` for the auxiliary-trained arm. [Image-only validation evidence](results/reproduction/table1-paired/oxford_pets/identified-arm/unimodal/validation-at-selection.csv) · [Paired image-only learning-rate comparison](results/reproduction/table1-paired/oxford_pets/identified-arm/unimodal/fixed-comparison.csv)

`oxford-readout-reference` compares the Table 1 readout with the three supervised full-data heads in Table 13. It checks all 7,349 class-token vectors for equality across the two protocols and replays all nine supervised checkpoints. The comparison averages each protocol over its own training seeds before resampling the shared images. [Table 13 comparison](results/reproduction/table1-readout/oxford_pets/table13/comparison.csv)

The `backbone-probe-grid` worker starts with the full-data Oxford Pets DINOv2-B/14 validation search, then covers the four alternate frozen backbones across nine datasets and six training sizes. It takes the Table 21 full-data CLIP search's compute slot when that search finishes. Each completed cell saves all validation candidates and the selected predictions' hashes for its nine heads.

For Figures 44–46, run `.venv/bin/python reproduce.py geometry --dataset sun397 --shots 1 2 4 8 16`, followed by `.venv/bin/python reproduce.py compare-geometry`. The comparison checks all 45 selected classifiers, reports training margins in head and original image coordinates, and reports both trained representations and class logits for clustering. The paper's bar labels give relative percentages. [Published annotations](reproduction/geometry_reference.csv)

For Figure 47, `.venv/bin/python reproduce.py figure47` checks the full class-head and caption-product matrices for 30 SUN397 checkpoints and compares the rank of the same-class caption with the published 30-row heatmap. The reference consists of ordinal colorbar levels sampled at the center of each PDF cell. Regenerate it with `.venv/bin/python -m reproduction.heatmap_reference PAPER.pdf OUTPUT.csv`. [Published cell levels](reproduction/geometry_heatmap_reference.csv)

For Table 20, `.venv/bin/python reproduce.py clip-finetune --datasets oxford_pets` trains the CLIP RN50 image tower and classification head from raw images, with an image-only control and both UML initializations. The caption encoder stays frozen. `--profile paper` searches the release's five auxiliary weights and two CuPL sampling options for each seed, saving the validation trajectory, recoverable optimizer state and selected held-out predictions. `--check-updates` compares both streams' logits with the release and verifies an actual image-encoder and classifier update. [Table 20 reference values](reproduction/clip_finetune_reference.csv)

For Tables 6, 7 and 9, `.venv/bin/python reproduce.py backbone-tuning --dataset oxford_pets` fine-tunes DINO ViT-B/16, DINO ViT-B/8 and DINOv2 ViT-B/14 on raw images. `--profile paper` searches the released caption weights and sampling options with the paper's fixed learning rate of 0.00005. `--check-updates` compares native and activation-checkpointed gradients on the same real images and captions. Checkpoints contain recoverable optimizer and sampler state, and every selected seed saves its held-out prediction vector. Table 8 is the same DINOv2-S/14 experiment as the full-data row of Table 2. The `backbone-tuning` queue follows the Oxford Pets Table 1 learning-rate search. [Published values for all four tables](reproduction/backbone_tune_reference.csv)

The released full fine-tuning YAML starts its positive auxiliary-weight grid at 0.2. The authors' general vision-language instructions below start at 0.3. The full image fine-tuning searches for Tables 2, 6–9 and 20 use the YAML, and the frozen DINO probes use the general grid. A previously completed fit with identical optimizer, data, and auxiliary weight can be reused with its original source hash. [Released fine-tuning grid](vision_language/configs/finetune.yaml)

Run `.venv/bin/python reproduce.py audio-prototypes --profile paper --wait` to apply the fixed prototype rule to the aligned ESC-50 sound classifiers as the baseline searches finish. The locked primary comparison uses 27 classes at one shot. Each class-bootstrap draw retains every repetition of a recording. Per-file outputs, audio-only controls and baseline hashes are under `results/reproduction/audio-prototypes`. [Audio transfer protocol](reproduction/prototype_audio_trial.json)

For Figure 6, `.venv/bin/python reproduce.py figure6` rebuilds the ESC-50 file folds and the OpenLLaMA CuPL label roster, re-selects saved probes on validation and replays their target-only predictions. The two UML initializations can be compared with the figure’s single audio-with-text bar. All six panels have numerical references read from the v1 PDF and checked against its relative-gain labels. [Figure 6 bar values](reproduction/audio_figure_reference.csv)

Run `.venv/bin/python reproduce.py audio-capacity` on CPU to measure the effect of adding text to an acoustic-only probe with exactly the same projection and head as randomly initialized UML. This diagnostic uses all 15 fixed-settings ESC-27 one-shot fits and records their matched initial tensors, validation choices and held-out predictions. [Diagnostic protocol](reproduction/audio_capacity_trial.json)

Run `.venv/bin/python reproduce.py compare-audio-setups --profile pilot` to join the Figure 6 and Table 25 comparisons by recording, original fold, support fold and optimizer seed. The resulting class-paired difference measures how much more the text helped in one setup than the other. Each setup keeps its own corresponding audio-only baseline.

For Figure 39, run `.venv/bin/python reproduce.py figure39`. The two Gaussian autoencoders share initialization and a 10,000-observation training budget within each of three seeds. The command measures held-out target error at each of 500 optimizer updates, verifies the reconstructed outputs directly from the matrices and saves the traces. The comparison uses the PDF's last plotted step, 499. The preceding Gaussian run also has an independent endpoint at 500 updates. [Published curve values](reproduction/gaussian_reference.csv)

For Figures 33–35, `.venv/bin/python reproduce.py audit-prompts` rebuilds the official SUN397 support and validation subsets, the class-name templates and the nested CuPL caption budgets. It reselects the saved heads from validation counts and checks each held-out prediction hash before reconstructing the published plot points. The evidence records the image roster, labels, predictions and checkpoint IDs. The `prompt-grid` service applies the same checks after each larger validation search. [Published prompt curves](reproduction/prompt_reference.csv)

For Table 28, `.venv/bin/python reproduce.py finetune-ratio` trains the full SUN397 vision encoder for both UML initializations at all five modality batch ratios. The two streams have independent shuffled orders. Validation selects the checkpoint using the same total-update budget at every ratio. Checkpoints record the optimizer, scheduler, random states, both stream positions and the validation trajectory for resumption. The `finetune-ratios` service follows the current benchmark queue. Use `--check-updates` to verify both training steps on actual images and captions.

For Table 29, `.venv/bin/python reproduce.py text-tuning` runs all three seeds of the image-only, frozen-text UML and trainable-text UML arms on Stanford Cars and SUN397. All arms fine-tune the DINOv2-S/14 image encoder. Both UML arms use the same 15 captions per eligible class, training batches, initial head and image tower, and fixed text loss weight of one. The paper leaves the text-specific optimizer settings unspecified. The trainable arm applies the same FP32 AdamW schedule to all 3,324,073,600 OpenLLaMA encoder parameters. `--check-updates` tests the full decoder gradient, optimizer update and cache parity on real examples. The `text-tuning` worker saves both optimizer states and chooses the image inference checkpoint on validation. [Fixed settings and printed values](reproduction/text_tuning_protocol.json) · [Measured gradient checks](results/reproduction/checks/text-tuning) · [Full training runs](results/reproduction/text-tuning)

| Paper target | Local implementation and comparison |
|---|---|
| Table 1, MultiBench | Reproduce each three-seed visual-only probe after selecting learning rate, dimension and curriculum on validation. MUStARD, MOSI, UR-FUNNY and MOSEI have public inputs. The MIMIC implementation requires an authorized local clinical dataset. |
| Table 1, standard vision/text | Reconstruct patch/token training on Oxford Pets, DTD and UCF101. The self-supervised pilots run after the MUStARD grid. Per-seed output records the assumptions about optimization. |
| Table 2 and Appendix E.1 | Run the nine frozen DINOv2-S/14 benchmarks at 1, 2 and 4 shots, then the validation grids, full-data image-backbone tuning, and additional frozen probes. Compare each dataset before computing the nine-dataset macro-average. Other backbones are further experiments. |
| Section 4.4 and E.4 | Reconstruct the DINOv2/OpenLLaMA and aligned CLIP surfaces and exchange rates on all nine datasets. Compare the fitted slopes, sample budgets and mean caption lengths. |
| Audio and Appendix E.13 | The aligned and unaligned audio-only and audio-plus-text arms use all five ESC folds. Tables 25 and 26 also have an aligned RN50 comparison using released alternate ImageNet support and the original evaluation photographs. The release covers 113 of the 1,890 requested train and validation occurrences. |
| Aligned CLIP and Appendix F.2 | Run frozen RN50 and ViT-B/16 probes for the nine public datasets at all five shot counts and full-data RN50 probes for Table 21. In `aligned-vision`, `--shots -1 --encoders clip_rn50` uses the entire training split. Each full-data classifier saves its held-out prediction hash and exact count after replay. The few-shot results compare to Tables 22 and 23 and include all three published RN50 class pairs. |
| Appendix E.14 and F | Gaussian fixed-budget reconstruction, MUStARD correlation trajectories, and saved-head margins, cluster indices and prototype products have local entry points. |
| Additional vision encoders, Appendix E.5 | Frozen-probe pilots for DINO-B/8, DINO-B/16, DINOv2-B/14 and DINOv2-L/14 on all nine public datasets. Compare each shot and the full-data probes to Tables 10–11, 13–16 and 18–19. |
| Unrelated text, Appendix E.9 | `reproduce.py unrelated-text` compares Stanford Cars captions, SUN397 captions and an image-only classifier on the official SUN397 splits. Table 24 leaves the cross-dataset label assignment unspecified. The reconstruction uses the cars' numerical class IDs and includes a related-caption control on exactly the same class rows. |
| Alternative language encoders, Appendix E.6 | `reproduce.py language-encoders --encoder bert` trains the SUN397 classifier at 1, 2, 4, 8 and 16 shots. The other arms are `roberta`, `gpt2`, `openllama` and `image_only`. The released pooling functions extract fixed float32 embeddings from revision-pinned checkpoints. Each selected probe records its validation candidates, exact test counts and prediction hash. The `paper` profile searches Table 5 settings. |
| Table 20, aligned vision fine-tuning | Train the CLIP RN50 image encoder on raw photographs for the image-only control and both UML initializations on all nine public datasets. The live report counts a method after all three seeds produce held-out predictions. |
| Table 29, frozen and trainable language encoders | The local worker fits the two paired UML arms and an image-only baseline for both datasets. The report counts each seed after replay on every validation and test image. |
| Figure 7, language-to-vision transfer | Compare scratch and pretrained BERT under frozen and staged training. The primary experiment needs the original ILSVRC photographs. A separately labeled run uses public, disjoint ImageNetV2 rosters. |
| Figures 5 and 12–15, ImageNet robustness | Evaluate the four complete shifted image sets. The report distinguishes released CLIP features, the DINOv2 supplemental training photos, and the original named ImageNet support. |

For Table 21, `aligned-vision --shots -1 --encoders clip_rn50 --profile paper` uses the repository's CLIP-specific validation grid with batch size 32, a fixed temperature and patience five. The general linear-probing grid in the paper's Table 5 also describes batch size eight, learnable scaling and patience ten. The full-data CLIP queue uses the release's CLIP settings. `reproduce.py audit-clip-full --profile paper` re-selects the validation winners, verifies the cached features and compares their held-out prediction hashes.

For Table 24, `unrelated-text --profile paper` runs the validation search on all four caption controls. `audit-unrelated` checks the assignment of all 196 captioned rows, reconstructs the selection from individual validation records and replays validation and test predictions.

The live report contains completed measurements. Each MultiBench paper grid includes the validation score for every seeded configuration and identifies the selection for each method. Training-state files, short gradient checks and queued commands have separate locations. [Local results](results/reproduction/report.md) · [Paper and appendix](https://arxiv.org/html/2510.08492v1)

We provide a complete environment configuration file that includes all necessary dependencies required packages. Clone the repository and install dependencies:


```bash
git clone https://github.com/sharut/Unpaired-MultiModal-Alignment.git
cd Unpaired-MultiModal-Alignment
conda env create -f environment.yml
conda activate uml
```

---

## Repository Structure

This repository is organized into two main experimental setups:

```
.
├── vision_language/            # Vision-Language experiments
│   ├── features.py             # Feature extraction from pre-trained models
│   ├── finetune.py             # Main training script for fine-tuning
│   ├── generate_fewshot.py     # Generate few-shot dataset splits
│   ├── engine/                 # Core implementation of model, datasets, loaders etc.
│   ├── descriptions/           
│   │   └── cupl/               # CUPL descriptors for datasets
│
└── MultiBench/                 # MultiBench experiments
    ├── main.py                 # Main file for MultiBench experiments
    ├── train.py                # Training logic and UML implementation
    ├── models.py               # Model architectures
    ├── datasets/               # Dataset loaders for various tasks
    ├── robustness/             # Robustness testing utilities
    ├── data_files/             # Preprocessed data files
```

---

## Datasets and Benchmarks

We provide two main experimental setups:

**Vision-Language Benchmarks**: Standard vision-language classification benchmarks include:
- **ImageNet** and variants (ImageNet-A, ImageNet-R, ImageNet-Sketch, ImageNetV2)
- **Fine-grained classification**: Caltech101, Oxford Pets, Oxford Flowers, Stanford Cars, FGVC Aircraft, Food101
- **Texture and scene recognition**: DTD (Describable Textures), SUN397
- **Action recognition**: UCF101

Follow the instructions from [cross_modal_adaptation](https://github.com/linzhiqiu/cross_modal_adaptation)'s `datasets.md` to download and prepare the datasets.

**MultiBench**: MultiBench provides diverse multimodal datasets spanning 
- **Affective computing**: [MUStARD](https://drive.google.com/drive/folders/1JFcX-NF97zu9ZOZGALGU9kp8dwkP7aJ7?usp=sharing), [CMU-MOSI](https://drive.google.com/drive/folders/1uEK737LXB9jAlf9kyqRs6B9N6cDncodq?usp=sharing), [CMU-MOSEI](https://drive.google.com/drive/folders/1A_hTmifi824gypelGobgl2M-5Rw9VWHv?usp=sharing), [UR-FUNNY](https://drive.google.com/drive/folders/1Agzm157lciMONHOHemHRSySmjn1ahHX1?usp=sharing)
- **Healthcare**: MIMIC
- and more

Follow the instructions from [MultiBench](https://github.com/pliang279/MultiBench)'s official github repository to download dataset files into `MultiBench/data_files/`. We used encoders and preprocessed features provided by the MultiBench repository. You can obtain processed data with `datasets/affect/get_data.py`, note that `sarcasm` means [MUsTARD](https://github.com/soujanyaporia/MUStARD) and `humor` means [UR-FUNNY](https://github.com/ROC-HCI/UR-FUNNY).
You can also train the model using raw data and other encoders designs. The original datasets are also publicly available at [MultimodalSDK](https://github.com/matsuolab/CMU-MultimodalSDK) for MOSI and MOSEI, MUsTARD and UR-Funny. 

## Usage
### (A) Vision-Language Benchmarks (Supervised Signal)
Here, we train UML under supervision from class labels. Specifically, we assume access to class labels $c_X$ for $x$ (say image) and $c_Y$ for $y$ (say text) and train a shared classifier $c(\cdot)$ on top of embeddings of $x$ and $y$ using modality-specific classification loss. Our implementation is based on [cross_modal_adaptation](https://github.com/linzhiqiu/cross_modal_adaptation) and supports experiments with various architectures (CLIP, DINOv2, OpenLLaMA). 

#### Configure Paths

After downloading datasets, configure the paths at `vision_language/engine/config/defaults.py`:

```bash
cd vision_language
vim engine/config/defaults.py
```

#### Dataset splits
To download existing  few-shot train/val splits for reproducibility, use the splits provided at `https://github.com/linzhiqiu/cross_modal_adaptation/tree/main/indices`. Splits are provided across seeds (1,2 and 3), shots (1, 2, 4, 8 and 16) and datasets (10 benchmarks) for reproducibility. If using provided splits, download them into `indices/` and set `FEW_SHOT_DIR` in `engine/config/defaults.py`. If you need different seeds or shot numbers, use `generate_fewshot.py`, example: 

```bash
python generate_fewshot.py -d --dataset fgvc_aircraft --train-shot 32 --seed 4
```

#### Feature Extraction
For faster training and efficient hyperparameter sweeps, we pre-extract features from frozen encoders. This is particularly useful for few-shot  linear probe or full finetuning experiments. To extract features for the whole dataset (`train_shot=-1`) using ViT-S/14 DINOv2 as the vision encoder and OpenLLaMA-3B as the text encoder,

```python
python features.py \
    --dataset fgvc_aircraft \
    --train-shot -1 \
    --seed 1 \
    --batch_size 8 \
    --descriptor_type gpt3_cupl \
    --text_augmentation vanilla
    --vision_model 'vit_small_patch14_dinov2.lvd142m' \
    --language_model 'openlm-research/open_llama_3b_v2'
```
To use CLIP vision and language encoders, use
```python
python features.py \
    --dataset fgvc_aircraft \
    --train-shot -1 \
    --seed 1 \
    --batch_size 8 \
    --descriptor_type gpt3_cupl \
    --clip_encoder 'ViT-B/16' 
```

#### Training

Train models using either configuration files (efficient for sweeps) or command-line arguments. For a single experiment, run:

```python
python finetune.py \
    --dataset fgvc_aircraft \
    --train-shot -1 \
    --seed 1 \
    --vision-model vit_small_patch14_dinov2.lvd142m \
    --language-model openlm-research/open_llama_3b_v2 \
    --modality crossmodal \
    --alpha 1.0 \
    --hyperparams full_ds_full_model_finetune \
    --image-augmentation crop \
    --eval-test
```

For hyperparameter search, edit `configs/finetune.yaml` to specify sweep parameters (e.g., multiple datasets, seeds, or alpha values), then run:

```bash
python finetune.py -s -c configs/finetune.yaml
```

The `-s` flag triggers a sweep over all hyperparameter combinations specified in the YAML file using `slurm`. To train unimodal models, use `--modality=image`. To train on the whole dataset use `--train-shot=-1` and for few-shot training, set `--train-shot` to the respective shot. While the code currently freezes the language model and trains the pretrained vision backbone and shared head, one can also freeze the vision backbone and only train the shared head to conduct linear probe experiments (as reported in our paper). After training, results are saved in the `experiments/` directory with logs and checkpoints. 

---

### (B) MultiBench Benchmarks (Self-Supervised Signal)

For a single experiment, run directly with command-line arguments:

```python
python main.py \
    --ds_name sarcasm \
    --modality xy \
    --lr 1e-4 \
    --zdim 40 \
    --num_epochs 30 \
    --step_k -1 \
    --n_seeds 3 \
    --pos_embd \
    --pos_learnable
```

For hyperparameter search, edit `configs/train.yaml` to specify sweep parameters, then run:

```bash
python main.py -s -c configs/train.yaml -o
```

The `-s` flag enables sweeping over all hyperparameter combinations defined in the YAML configuration using slurm.

---
## Results

![teaser](assets/main_table.jpg)

---

## Tips and Best Practices

For both sets of experiment,starting with pre-extracted features enables faster iteration during hyperparameter tuning. In vision–language experiments, we explore a range of cross-modal weighting coefficients ($\alpha \in {0.0, 0.3, 0.5, 0.7, 1.0, 1.5}$) to identify the optimal balance between modalities and use GPT-3 descriptors (`text_type='gpt3_cupl'`) for stronger text representations. Extensive hyperparameter sweeps over learning rate, weight decay, and related parameters are conducted to ensure optimal performance. For MultiBench experiments, we vary `step_k` values, e.g., $-1$ (jointly training on $X$ and $Y$ from the start), $10$, or $20$ etc. to first warm-start the model on $Y$ alone for `step_k` epochs before co-training on $X$ and $Y$ (without supervision). Tune the latent dimension zdim according to dataset complexity, with smaller datasets using smaller values to prevent overfitting.

---

<a name="bibtex"></a>
## Citation

If you find this work useful, please cite:

```bibtex
@article{gupta2025better,
  title={Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models},
  author={Gupta, Sharut and Sundaram, Shobhita and Wang, Chenyu and Jegelka, Stefanie and Isola, Phillip},
  journal={arXiv preprint},
  year={2025}
}
```

---
