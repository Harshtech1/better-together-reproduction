"""Count completed comparisons from the saved results for the paper's protocols."""
import csv
import json
import math
import statistics
from itertools import chain, product


PUBLIC_VISION = ("oxford_pets", "dtd", "caltech101", "oxford_flowers", "ucf101",
                 "fgvc_aircraft", "stanford_cars", "food101", "sun397")
CLIP_ENCODERS = ("clip_rn50", "clip_vit_b16")
CLIP_SHOTS = (1, 2, 4, 8, 16)
PROBE_METHODS = ("unimodal", "uml", "uml_init")
OTHER_BACKBONES = ("dinov2_b14", "dino_b16", "dino_b8", "dinov2_l14")
LANGUAGE_ENCODERS = ("image_only", "openllama", "bert", "roberta", "gpt2")


def methods_for(shot):
    methods = list(PROBE_METHODS)
    if shot == 1:
        methods.extend(("trimmed", "capacity_control"))
    return methods


def complete_records(path, methods, seeds):
    if not path.is_file():
        return False
    rows = json.loads(path.read_text())["records"]
    expected = set(product(methods, seeds))
    return (len(rows) == len(expected) and {(r["method"], r["seed"]) for r in rows} == expected
            and all(r["n_test"] > 0 for r in rows))


def prompt_runs(root, study, profile="pilot"):
    runs = {}
    for shots in CLIP_SHOTS:
        folder = root/"prompts"/study/f"{shots}shot-{profile}-1_2_3"
        summary = folder/"summary.json"
        if not summary.exists():
            continue
        run = json.loads(summary.read_text())
        protocol = run["protocol"]
        if ((protocol["study"], protocol["profile"], protocol["seeds"], protocol["shots"]) != (study, profile, [1,2,3], shots)
                or protocol != json.loads((folder/"protocol.json").read_text())):
            raise ValueError(f"Prompt-study summary disagrees with the run protocol at {folder}")
        with (folder/"per-seed.csv").open(newline="") as f:
            records = list(csv.DictReader(f))
        expected = {(s, "none", "0", "unimodal") for s in (1,2,3)}
        for seed, method in product((1,2,3), ("uml", "uml_init")):
            if study == "granularity":
                expected.update((seed,p,"",method) for p in ("vanilla","cupl"))
            else:
                from .prompt_reference import TEXT_SHOTS
                expected.update((seed,"count",str(n),method) for n in TEXT_SHOTS[1:])
        actual = {(int(r["seed"]),r["prompt"],r["text_shots_per_class"],r["method"]) for r in records}
        if (actual != expected or len(records) != len(expected) or run["checkpoints"] != len(records)
                or len(run["comparison"]) != (6 if study == "granularity" else 16)
                or not (folder/"validation.csv").is_file() or not (folder/"comparison.csv").is_file()):
            raise ValueError(f"Incomplete prompt-study result at {folder}")
        runs[shots] = (folder, run)
    return runs


def clip_cells(root, profile="pilot"):
    cells = {}
    fewshot = product(CLIP_ENCODERS, PUBLIC_VISION, CLIP_SHOTS)
    full = product(("clip_rn50",), PUBLIC_VISION, (-1,))
    for encoder, dataset, shot in chain(fewshot, full):
        directory = root / "aligned" / encoder / dataset / f"{shot}shot-{profile}-1_2_3"
        summary = directory / "summary.json"
        if not summary.is_file():
            continue
        run = json.loads(summary.read_text())
        if (run["encoder"], run["dataset"], run["shots"], run["profile"], run["seeds"]) != (
                encoder, dataset, shot, profile, [1, 2, 3]):
            raise ValueError(f"CLIP configuration differs from its result directory: {directory}")
        with (directory / "per-seed.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if (len(rows) != 9 or {(r["method"], int(r["seed"])) for r in rows} != set(product(PROBE_METHODS, (1, 2, 3)))):
            raise ValueError(f"Incomplete CLIP seed results: {directory}")
        methods = {row["method"]: row for row in run["comparison"]}
        if len(run["comparison"]) != len(PROBE_METHODS) or set(methods) != set(PROBE_METHODS):
            raise ValueError(f"Incomplete CLIP method comparison: {directory}")
        for method, result in methods.items():
            mean = statistics.mean(float(r["test_pct"]) for r in rows if r["method"] == method)
            if not math.isclose(mean, result["local_pct"], abs_tol=1e-9):
                raise ValueError(f"CLIP seed scores differ from the reported mean: {directory} {method}")
        if shot == -1 and any(len(r.get("predictions_sha256", "")) != 64 or len(r.get("checkpoint_sha256", "")) != 64
                              or int(r["n_test"]) <= 0 or not math.isclose(100 * int(r["correct"]) / int(r["n_test"]),
                                                                          float(r["test_pct"]), abs_tol=1e-9) for r in rows):
            raise ValueError(f"Incomplete CLIP full-data checkpoint replay at {directory}")
        cells[encoder, shot, dataset] = methods
    return cells


def project_counts(root, clip=None):
    reports = root / "reports"
    rows = []
    from .neuron_figure_report import completed as checked_neurons
    rows.append(("Figures 10, 11 and 40 · MUStARD neuron and clip replay", 3 if checked_neurons(root) else 0, 3,
                 "Three seeds, ten printed units and paired raw activations on all three official splits"))
    from .holdout_report import verified_cells as holdout_cells
    rows.append(("Controlled prototype comparison on new one-shot splits", len(holdout_cells(root)), len(PUBLIC_VISION),
                 "9 public datasets, 3 paired seeds and 7 independently replayed readouts"))
    from .clip_prototype_report import completed as clip_prototypes
    rows.append(("Controlled one-shot prototype transfer to aligned CLIP",len(clip_prototypes(root)),18,
                 "Nine public datasets and two encoders, three seeds and seven readouts per pair"))
    for profile, label in (("pilot", "fixed settings"), ("paper", "validation grid")):
        done = 0
        for dataset, shot in product(PUBLIC_VISION, (1, 2, 4)):
            methods = methods_for(shot)
            path = reports / f"{dataset}-{shot}shot-{profile}-12800-{'_'.join(methods)}-1_2_3.json"
            done += complete_records(path, methods, (1, 2, 3))
        rows.append((f"Table 2 · frozen image probes, {label}", done, 27, "9 datasets × 3 shot counts, 3 seeds each"))
    for label, shots in (("Table 17 · 8- and 16-shot frozen image probes", (8,16)),
                         ("Table 12 · full-data frozen image probes", (-1,))):
        for profile, description in (("pilot","fixed settings"),("paper","validation grid")):
            done = sum(complete_records(reports / f"{ds}-{shot}shot-{profile}-12800-unimodal_uml_uml_init-1_2_3.json",
                                        PROBE_METHODS, (1,2,3)) for ds, shot in product(PUBLIC_VISION, shots))
            rows.append((label + ", " + description, done, len(PUBLIC_VISION) * len(shots), "9 public datasets, 3 seeds each"))
    tuned = sum(complete_records(reports / f"{ds}-finetune-paper-12800-unimodal_uml_uml_init-1_2_3.json",
                                 PROBE_METHODS, (1, 2, 3)) for ds in PUBLIC_VISION)
    rows.append(("Table 2 · full backbone fine-tuning, validation grid", tuned, 9, "3 methods per dataset"))
    from .backbone_tuning_report import completed as tuned_dino
    for profile,label in (("pilot","fixed settings"),("paper","validation grid")):
        rows.append((f"Tables 6, 7 and 9 · additional full-data vision fine-tuning, {label}",len(tuned_dino(root,profile)),81,
                     "3 DINO backbones × 9 public datasets × 3 arms, with 3 seeds per arm"))
    alternate = {"pilot":set(),"paper":set()}
    for path in (root / "backbones").glob("*/*/*shot-*-1_2_3/summary.json"):
        run = json.loads(path.read_text())
        if (run["dataset"] in PUBLIC_VISION and run["backbone"] in OTHER_BACKBONES and run["shots"] in (*CLIP_SHOTS, -1)
                and run["profile"] in alternate and run["seeds"] == [1, 2, 3] and len(run["comparison"]) == 3
                and {(r["method"], r["shots"]) for r in run["comparison"]} == {(m, run["shots"]) for m in PROBE_METHODS}
                and (path.parent / "per-seed.csv").is_file() and (path.parent / "validation.csv").is_file()):
            alternate[run["profile"]].add((run["backbone"], run["dataset"], run["shots"]))
    rows.append(("Appendix E.5 · other frozen vision backbones", len(alternate["pilot"]), 216,
                 "4 encoders × 9 public datasets × 6 training set sizes, 3 seeds"))
    rows.append(("Appendix E.5 · other frozen vision backbones, validation grid", len(alternate["paper"]), 216,
                 "Four DINO encoders, nine datasets, six training sizes and three seeds per method"))
    for profile, label in (("pilot", "fixed settings"), ("paper", "validation grid")):
        bench = sum(complete_records(reports / f"{ds}-{profile}-x-100-0_1_2.json", ("unimodal", "uml"), (0, 1, 2))
                    for ds in ("mustard", "mosi", "ur_funny", "mosei"))
        rows.append((f"Table 1 · public MultiBench, {label}", bench, 4, "The clinical MIMIC-III row requires authorized data"))
    tokens = sum(complete_records(root/"ssl"/f"{ds}-pilot-100epochs-0_1_2.json", ("unimodal", "uml"), (0, 1, 2))
                 for ds in ("oxford_pets", "dtd", "ucf101"))
    rows.append(("Table 1 · self-supervised image and text pilots", tokens, 3, "Oxford Pets, DTD and UCF101"))
    from .ssl_report import completed as checked_ssl
    rows.append(("Table 1 · self-supervised image and text three-rate search", len(checked_ssl(root,"lr-grid")), 6,
                 "3 datasets × 2 arms, with 3 seeds and 3 learning rates per arm"))
    if clip is None:
        clip = clip_cells(root)
    from .audio_table import completed as audited_audio
    from .esc_image_report import completed as esc_image_cells
    from .audio_figure_report import figure6_cells
    from .audio_prototype_report import completed as audio_transfers
    for profile, label in (("pilot","fixed settings"),("paper","validation grid")):
        rows.append((f"Figure 6 · unaligned audio-target checkpoint replay, {label}", len(figure6_cells(root,profile)), 6,
                     "6 subset and shot combinations, 3 methods × 5 support folds × 3 seeds per combination"))
        rows.append((f"Table 25 · audio target, {label}", len(audited_audio(root,profile)), 24,
                     "Original data protocol. The public archive covers a subset of the requested ImageNet training examples"))
        alternate = esc_image_cells(root,profile)
        rows.append((f"Table 25 · alternate ImageNet auxiliary support, {label}",2*sum(t=="audio" for t,n,k in alternate),12,
                     "Two image-auxiliary arms, five official audio folds and three optimizer seeds"))
        rows.append((f"Table 26 · alternate ImageNet target support, {label}",4*sum(t=="image" for t,n,k in alternate),24,
                     "Four arms with the original image train/validation partition and all official test photographs"))
        rows.append((f"Controlled support-prototype transfer to ESC, {label}", len(audio_transfers(root, profile)), 6,
                     "ESC-19 and ESC-27 at 1, 2, 4 shots, with five arms, five folds and three optimizer seeds"))
    rows.append(("Table 21 · full-data aligned CLIP pilots", sum(shot == -1 for _,shot,_ in clip), 9,
                 "9 public datasets, frozen ResNet-50 and text encoder, 3 seeds each"))
    clip_grid = clip_cells(root, "paper")
    from .clip_finetune_report import completed as tuned_clip
    for profile, label in (("pilot", "fixed settings"), ("paper", "validation grid")):
        rows.append((f"Table 20 · full CLIP RN50 fine-tuning, {label}", len(tuned_clip(root,profile)), 27,
                     "9 datasets × 3 methods. Each finished method includes three trained image encoders and held-out predictions"))
    rows.append(("Table 21 · full-data aligned CLIP validation grid", sum(shot == -1 for _,shot,_ in clip_grid), 9,
                 "Released CLIP optimizer grid, batch size 32, fixed temperature and patience 5"))
    from .unrelated import completed as unrelated_results
    rows.append(("Table 24 · SUN397 with unrelated Stanford Cars text", 3 * len(unrelated_results(root)), 15,
                 "5 shot counts × 3 published arms, with a local class-coverage control"))
    rows.append(("Table 24 · SUN397 with unrelated Stanford Cars text, validation grid",3*len(unrelated_results(root,"paper")),15,
                 "5 shot counts × 3 published arms, plus the matched-coverage control"))
    rows.append(("Tables 22–23 · aligned CLIP pilots", sum(shot in CLIP_SHOTS for _,shot,_ in clip), 90,
                 "9 public datasets × 2 encoders × 5 shot counts"))
    from .clip_fewshot_report import completed as verified_clip_fewshot
    from .decision_report import completed as verified_decisions
    from .common import file_hash
    for profile,label in (("pilot","fixed settings"),("paper","validation grid")):
        rows.append((f"Tables 22–23 · CLIP few-shot checkpoint replay, {label}",len(verified_clip_fewshot(root,profile)),90,
                     "Both encoders, nine public datasets and five shot counts, three methods and three seeds per cell"))
        for table, directory, protocol in ((22,"imagenet-rn50","Alternate, named support in each original class and partition"),
                                           (23,"imagenet-vitb16","Inferred support order from a second pre-cropped feature release")):
            done=0
            for k in CLIP_SHOTS:
                path=root/directory/f"table{table}"/profile/f"{k}shot/summary.json"
                if path.is_file():
                    cell=json.loads(path.read_text())
                    if (cell["runs"]==9 and cell["validation_candidates"]==(9 if profile=="pilot" else 378) and
                            all(file_hash(path.parent/p)==h for p,h in cell["files"].items())):
                        done+=1
            rows.append((f"Table {table} · 1,000-class ImageNet, {label}",done,5,protocol+" · Three seeds and all 50,000 test images"))
        rows.append((f"Figures 41–43 · exact illustrated decisions, {label}",len(verified_decisions(root,profile)),3,
                     "Four pictured training photos and one pictured test photo per class pair, plus its full test roster"))
    for folder, label in (("audio", "aligned"), ("audio-unaligned", "unaligned")):
        count = 0
        for subset, shot in product((19, 27), (1, 2, 4)):
            directory = root/folder/f"esc-{subset}-{shot}shot-pilot-0_1_2"
            path = directory/"summary.json"
            if path.is_file():
                means = json.loads(path.read_text())["five_fold_means"]
                if sorted(row["seed"] for row in means) == [0, 1, 2] and (directory/"per-fold-seed.csv").is_file():
                    count += 1
        rows.append((f"Audio target · {label} text pilots", count, 6, "2 ESC subsets × 3 shot counts, 5 folds and 3 seeds"))
    surfaces = set()
    for path in (root / "ratios").glob("*/*/summary.json"):
        run = json.loads(path.read_text())
        if run["dataset"] in PUBLIC_VISION and run.get("head", "text") == "text" and run["seeds"] == [1, 2, 3]:
            encoder = run.get("encoder", "dino")
            if encoder in ("dino", "clip_rn50") and (path.parent/"surface.png").is_file():
                surfaces.add((run["dataset"], encoder))
    rows.append(("Section 4.4 · image and text pilots through five captions", len(surfaces), 18,
                 "Oxford Pets' full 0–5 caption range and partial ranges on the other eight datasets, two encoders"))
    from .ratio_figure_report import completed as budget_surfaces
    rows.append(("Figures 8–9 · Oxford Pets budget checkpoint and contour replay",len(budget_surfaces(root)),4,
                 "2 encoders × 2 initializations, three seeds at 30 image and caption budgets"))
    from .ratio_appendix_report import measured as appendix_budgets
    appendix = appendix_budgets(root)
    rows.append(("Figures 16–31 · complete appendix image and caption surfaces",sum(full is not None for _,full,_ in appendix.values()),16,
                 "8 datasets × 2 encoders, five image budgets, 0–15 or 0–16 captions per class"))
    rows.append(("Figures 16–31 · integer budget coordinates with verified predictions",sum(5*len(c) for c,_,_ in appendix.values()),1320,
                 "Three seeds at each coordinate, using the printed vertical range of each figure"))
    batch = sum((root/"batch-ratio"/"sun397"/f"{shot}shot-1_2_3"/"summary.json").is_file() for shot in CLIP_SHOTS)
    rows.append(("Table 27 · ratio of text to image batches", batch, 5, "SUN397, 5 shot counts"))
    for profile, label in (("pilot", "fixed settings"), ("paper", "validation grid")):
        path = root / "geometry-comparison" / profile / "summary.json"
        ready = json.loads(path.read_text()) if path.is_file() else {}
        count = ready.get("distinct_published_labels",0) if ready.get("matched_checkpoints")==45 else 0
        rows.append((f"Figures 44–46 · SUN397 geometric measurements, {label}", count, 26,
                     "Published percentage changes in five margin, four silhouette, and four DB-index panels, two UML methods"))
        heatmap = root / "heatmap-alignment" / profile / "summary.json"
        verified = json.loads(heatmap.read_text()) if heatmap.is_file() else {}
        rows.append((f"Figure 47 · same-class caption ranking, {label}", verified.get("checkpoints",0), 30,
                     "2 initializations × 5 shot counts × 3 seeds, compared with ordinal levels in the 30-class paper heatmap"))
    from .finetune_ratio_report import completed as finetune_ratios
    rows.append(("Table 28 · full fine-tuning at five batch ratios", len(finetune_ratios(root)) if (root / "finetune-ratio").is_dir() else 0, 10,
                 "SUN397, standard and text-initialized UML, 3 seeds per ratio"))
    from .text_tuning_report import completed as text_tuning_runs
    rows.append(("Table 29 · frozen versus trainable text encoder", len(text_tuning_runs(root)), 18,
                 "Stanford Cars and SUN397, image only and two UML arms, three seeds per arm"))
    from .language_report import completed as language_cells
    for profile, label in (("pilot","fixed settings"),("paper","validation grid")):
        rows.append((f"Figure 32 · SUN397 language encoders, {label}", len(language_cells(root, profile)), 25,
                     "Image only and four caption encoders at five shot counts, 3 seeds each"))
    for study, name, comparisons in (("granularity", "Figures 33–34 · class names and descriptions", 30),
                                     ("counts", "Figure 35 · number of text prompts", 80)):
        done = sum(len(run["comparison"]) for _,run in prompt_runs(root, study).values())
        rows.append((name, done, comparisons, "SUN397 plotted points, fixed settings, 3 seeds per point"))
        done = sum(len(r["comparison"]) for _,r in prompt_runs(root,study,"paper").values())
        rows.append((name+", validation grid",done,comparisons,"SUN397 plotted points with per-seed validation selection"))
    from .prompt_report import audited as verified_prompts
    for profile,label in (("pilot","fixed settings"),("paper","validation grid")):
        rows.append((f"Figures 33–35 · prompt and checkpoint replay, {label}",
                     sum(r["plot_points"] for r,_ in verified_prompts(root,profile).values()),110,
                     "All five image budgets, both initializations, selected checkpoints and the original caption subsets"))
    shift = root / "imagenet-shifts"
    if (root / "imagenet-esc/unaligned-dino/supplemental/inputs/summary.json").is_file():
        from .esc_dino_report import completed as dino_esc_results
        for profile, label in (("pilot", "fixed settings"), ("paper", "validation search")):
            done = dino_esc_results(root, "supplemental", profile)
            for target, figure in (("audio", 6), ("image", 36)):
                rows.append((f"Figure {figure} · DINOv2 ImageNet-ESC {target} target, {label}",
                             sum(t == target for t, _, _ in done), 6,
                             "Two class subsets, three shot counts, five folds, three seeds and individually replayed decisions on supplemental photos or original recordings"))
    if shift.is_dir():
        for profile, label in (("pilot","fixed settings"),("paper","validation grid")):
            cells = list((shift/"transfer").glob(f"*/*/{profile}/*shot/summary.json"))
            rows.append((f"Figures 5 and 12–15 · full-domain CLIP sensitivity, {label}", len(cells),40,
                         "Four entire test sets × two released ImageNet encoders × five shot counts, three seeds per arm"))
        native = (shift/"dino/supplemental/transfer").glob("*/pilot/1shot/summary.json")
        completed_arms = sum(len(json.loads(p.read_text())["identity"]["fits"]) for p in native)
        rows.append(("Figure 12 · one-shot DINOv2 with disjoint supplemental training photos",completed_arms,12,
                     "Four entire test sets × three methods, each averaged over three seeds"))
        budgets = shift / "dino/supplemental-budgets"
        if (budgets / "plan/summary.json").is_file():
            from .shift_budgets import completed as budget_results
            for p, label in (("pilot", "fixed settings"), ("paper", "validation search")):
                n = sum(len(m["identity"]["fits"]) for _, m in budget_results(budgets, p).values())
                rows.append((f"Figures 13–15 · DINOv2 with disjoint supplemental photos, {label}", n, 36,
                             "Three shot counts, four test domains and three methods, with three source seeds per method"))
    return rows
