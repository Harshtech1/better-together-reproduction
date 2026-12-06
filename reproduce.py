"""Reproduce the experiments on a single machine from the repository root."""
import argparse
from reproduction.coverage import LANGUAGE_ENCODERS, OTHER_BACKBONES, PUBLIC_VISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prepare = subs.add_parser("prepare", help="Download and verify published inputs")
    prepare.add_argument("assets", nargs="+")
    features = subs.add_parser("features", help="Cache frozen DINOv2 and OpenLLaMA embeddings")
    features.add_argument("--dataset", default="oxford_pets")
    features.add_argument("--kind", nargs="+", choices=["image", "text"], default=["image", "text"])
    features.add_argument("--batch-size", type=int, default=32)
    features.add_argument("--device", default="cuda")
    ssl_features = subs.add_parser("ssl-features", help="Cache full patch and token sequences for Table 1")
    ssl_features.add_argument("--dataset", choices=["oxford_pets", "dtd", "ucf101"], default="oxford_pets")
    ssl_features.add_argument("--device", default="cuda")
    ssl = subs.add_parser("ssl-vision", help="Train the Table 1 four-layer, four-head autoregressive vision/text model")
    ssl.add_argument("--dataset", choices=["oxford_pets", "dtd", "ucf101"], default="oxford_pets")
    ssl.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    ssl.add_argument("--epochs", type=int, default=100)
    ssl.add_argument("--profile", choices=["pilot","lr-grid"], default="pilot")
    ssl.add_argument("--device", default="cuda")
    aligned = subs.add_parser("aligned-vision", help="Frozen CLIP baselines for Tables 21–23 and Appendix F.2")
    aligned.add_argument("--datasets", nargs="+", default=["oxford_pets","dtd","oxford_flowers"])
    aligned.add_argument("--encoders", nargs="+", choices=["clip_rn50","clip_vit_b16"], default=["clip_rn50"])
    aligned.add_argument("--shots", type=int, nargs="+", choices=[-1,1,2,4,8,16], default=[2], help="Use -1 for all training images in Table 21")
    aligned.add_argument("--seeds", type=int, nargs="+", default=[1,2,3])
    aligned.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    aligned.add_argument("--device", default="cuda")
    aligned.add_argument("--feature-device", help="Device used to produce the frozen embeddings, defaults to the probe device")
    unrelated = subs.add_parser("unrelated-text", help="Table 24, SUN397 classification with unrelated Stanford Cars captions")
    unrelated.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    unrelated.add_argument("--seeds", type=int, nargs="+", default=[1,2,3])
    unrelated.add_argument("--device", default="cpu")
    unrelated.add_argument("--profile", choices=["pilot","paper"],default="pilot")
    unrelated_audit = subs.add_parser("audit-unrelated",help="Replay the four Table 24 caption controls and validate their classifier rows")
    unrelated_audit.add_argument("--shots",type=int,nargs="+",choices=[1,2,4,8,16],default=[1,2,4,8,16])
    unrelated_audit.add_argument("--profile",choices=["pilot","paper"],default="pilot")
    unrelated_audit.add_argument("--device",default="cpu")
    languages = subs.add_parser("language-encoders", help="Compare four frozen text encoders and image-only training on SUN397 for Figure 32")
    languages.add_argument("--encoder", choices=LANGUAGE_ENCODERS, required=True)
    languages.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    languages.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    languages.add_argument("--device", default="cpu", help="Device for training the classifier")
    languages.add_argument("--feature-device", default="cuda", help="Device used to extract the frozen language embeddings")
    language_features = subs.add_parser("language-features", help="Cache and verify the alternate Figure 32 SUN397 caption embeddings")
    language_features.add_argument("--encoders", nargs="+", choices=["bert","roberta","gpt2"], default=["bert","roberta","gpt2"])
    language_features.add_argument("--device", default="cuda")
    holdout = subs.add_parser("prototype-holdout", help="Test the unchanged one-shot prototype rule on reserved training images")
    holdout.add_argument("--datasets", nargs="+", choices=PUBLIC_VISION, default=list(PUBLIC_VISION))
    holdout.add_argument("--device", default="cuda")
    holdout_mode = holdout.add_mutually_exclusive_group()
    holdout_mode.add_argument("--prepare-only", action="store_true", help="Record all nine partitions before training")
    holdout_mode.add_argument("--audit-only", action="store_true", help="Replay predictions and verify saved evidence")
    audit = subs.add_parser("audit-table2", help="Replay held-out predictions from saved Table 2 checkpoints")
    audit.add_argument("--datasets", nargs="+", default=["oxford_pets","dtd","caltech101","oxford_flowers","ucf101","fgvc_aircraft","stanford_cars","food101","sun397"])
    audit.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16,-1], default=[1,2,4])
    audit.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    audit.add_argument("--device", default="cuda")
    audit.add_argument("--wait-for-reports", action="store_true")
    clip_audit = subs.add_parser("audit-clip-full", help="Re-select and replay the Table 21 full-data CLIP checkpoints")
    clip_audit.add_argument("--datasets", nargs="+", choices=PUBLIC_VISION, default=list(PUBLIC_VISION))
    clip_audit.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    clip_few = subs.add_parser("audit-clip-fewshot", help="Replay Tables 22–23 on official few-shot splits and audit the class pairs in Figures 41–43")
    clip_few.add_argument("--datasets", nargs="+", choices=PUBLIC_VISION, default=list(PUBLIC_VISION))
    clip_few.add_argument("--encoders", nargs="+", choices=["clip_rn50","clip_vit_b16"], default=["clip_rn50","clip_vit_b16"])
    clip_few.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    clip_few.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    clip_few.add_argument("--device", choices=["original","cpu","cuda"], default="original")
    clip_few.add_argument("--resume",action="store_true",help="Reuse completed native-device audit files after checking their evidence hashes")
    pairs = subs.add_parser("decision-figures",help="Replay exact photographed support and test examples from v1 Figures 41–43")
    pairs.add_argument("--datasets",nargs="+",choices=["oxford_pets","dtd","oxford_flowers"],default=["oxford_pets","dtd","oxford_flowers"])
    pairs.add_argument("--profile",choices=["pilot","paper"],default="pilot")
    checks = subs.add_parser("audit-paper-results", help="Verify completed public Table 1 MultiBench and Table 2 few-shot searches")
    checks.add_argument("--wait", action="store_true", help="Keep checking new reports while the training services run")
    follow = subs.add_parser("follow-prototypes", help="Score the prototype trial as each independent paper-grid replay finishes")
    follow.add_argument("--wait", action="store_true", help="Follow new validation-selected checkpoints until all 27 reports arrive")
    warmup = subs.add_parser("check-curriculum", help="Compare target-first and auxiliary-first warmup on MUStARD validation")
    warmup.add_argument("--device", default="cuda")
    pooling = subs.add_parser("check-pooling", help="Compare padded and observed-frame means on the saved MUStARD encoders")
    pooling.add_argument("--device", default="cuda")
    audit_mb = subs.add_parser("audit-multibench", help="Refit target-only probes on saved MultiBench encoders and replay test scores")
    audit_mb.add_argument("--dataset", choices=["mustard","mosi","mosei","ur_funny","mimic","mimic_legacy"], default="mustard")
    audit_mb.add_argument("--profile", choices=["paper","pilot","warmup"], default="paper")
    audit_mb.add_argument("--warm-modality", choices=["x","y","release-y"], default="x")
    audit_mb.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    audit_mb.add_argument("--device", default="cuda")
    prompts = subs.add_parser("prompt-study", help="Reproduce the SUN397 prompt ablations in Figures 33–35")
    prompts.add_argument("--study", choices=["granularity","counts"], required=True)
    prompts.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    prompts.add_argument("--seeds", type=int, nargs="+", choices=[1,2,3], default=[1,2,3])
    prompts.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    prompts.add_argument("--device", default="cpu")
    prompts.add_argument("--feature-device", default="cuda", help="Device for the class-name language embeddings")
    schedule = subs.add_parser("batch-ratio", help="SUN397 single-modality batch schedules from Table 27")
    schedule.add_argument("--shots", nargs="+", type=int, choices=[1,2,4,8,16], default=[1,2,4,8,16])
    schedule.add_argument("--seeds", nargs="+", type=int, default=[1,2,3])
    schedule.add_argument("--device", default="cuda")
    vision = subs.add_parser("vision", help="Table 2 frozen-feature probe and initialization comparison")
    vision.add_argument("--dataset", default="oxford_pets")
    vision.add_argument("--shots", type=int, choices=[-1, 1, 2, 4, 8, 16], default=1)
    vision.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    vision.add_argument("--methods", nargs="+", choices=["unimodal","uml","uml_init","trimmed","capacity_control"],
                        default=["unimodal","uml","uml_init","trimmed","capacity_control"])
    vision.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    vision.add_argument("--max-steps", type=int, default=12800)
    vision.add_argument("--device", default="cuda")
    ft = subs.add_parser("finetune", help="Table 2 full-data DINOv2 fine-tuning")
    ft.add_argument("--dataset", default="oxford_pets")
    ft.add_argument("--seeds", nargs="+", type=int, default=[1,2,3])
    ft.add_argument("--methods",nargs="+",choices=["unimodal","uml","uml_init"],default=["unimodal","uml_init"])
    ft.add_argument("--profile",choices=["pilot","paper"],default="pilot")
    ft.add_argument("--max-steps",type=int,default=12800)
    ft.add_argument("--device",default="cuda")
    text_ft = subs.add_parser("text-tuning", help="Table 29 full fine-tuning with frozen or trainable OpenLLaMA")
    text_ft.add_argument("--datasets", nargs="+", choices=["stanford_cars","sun397"], default=["stanford_cars","sun397"])
    text_ft.add_argument("--methods", nargs="+", choices=["unimodal","frozen","unfrozen"], default=["unimodal","frozen","unfrozen"])
    text_ft.add_argument("--seeds", nargs="+", type=int, choices=[1,2,3], default=[1,2,3])
    text_ft.add_argument("--device", default="cuda")
    text_ft.add_argument("--check-updates", action="store_true", help="Measure a real joint image and full decoder training update")
    train = subs.add_parser("multibench", help="Table 1 target-only linear probes")
    train.add_argument("--dataset", choices=["mustard", "mosi", "mosei", "ur_funny", "mimic", "mimic_legacy"], default="mustard")
    train.add_argument("--profile", choices=["pilot", "paper","warmup"], default="pilot")
    train.add_argument("--warm-modality", choices=["x", "y","release-y"], default="x")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    train.add_argument("--device", default="cuda")
    train.add_argument("--source-sha256", help="Resume a prior sweep using its locally archived MultiBench runner")
    gauss = subs.add_parser("gaussian", help="Appendix E.14 fixed-budget reconstruction")
    subs.add_parser("figure39", help="Measure and replay the two held-out Gaussian reconstruction trajectories")
    paired = subs.add_parser("pair-table1", help="Compare the paired Table 1 predictions at the held-out item level")
    paired.add_argument("--datasets", nargs="+", choices=["mustard","oxford_pets","dtd","ucf101"], default=["mustard","oxford_pets"])
    paired.add_argument("--device", default="cuda")
    paired.add_argument("--vision-profile", choices=["pilot","lr-grid"], default="pilot")
    paired.add_argument("--wait", action="store_true", help="Process each vision arm as its independent replay completes")
    readout = subs.add_parser("table1-readout", help="Test the registered probability blend on the original Table 1 checkpoints")
    readout.add_argument("--datasets", nargs="+", choices=["oxford_pets","mustard","dtd","ucf101"])
    readout.add_argument("--vision-profile", choices=["pilot", "lr-grid"], default="pilot")
    readout.add_argument("--device", default="cuda")
    readout.add_argument("--audit-only", action="store_true", help="Recompute every class probability from the saved embeddings on CPU")
    raw_control = subs.add_parser("table1-raw-control", help="Replay the fixed DINO readout on DTD or UCF101 before applying the registered UML blend")
    raw_control.add_argument("--datasets", nargs="+", choices=["dtd", "ucf101"], default=["dtd"])
    raw_control.add_argument("--device", default="cpu")
    subs.add_parser("follow-oxford-readout", help="Apply the fixed visual readout when the selected Oxford Pets classifiers are ready")
    subs.add_parser("oxford-readout-reference", help="Replay the Oxford Pets Table 13 supervised heads and compare them on the same Table 1 image features")
    inp = subs.add_parser("imagenet-esc-inputs", help="Match the two RN50 releases to ImageNet filenames and audit their few-shot coverage")
    inp.add_argument("--download", action="store_true", help="Fetch missing pinned public features and metadata")
    vit_inputs = subs.add_parser("imagenet-vit-inputs", help="Audit 24,000 named ViT-B/16 training anchors and the official image test set")
    vit_inputs.add_argument("--download", action="store_true", help="Fetch the pinned public feature releases")
    shifts = subs.add_parser("shift-features", help="Encode a complete published ImageNet distribution-shift test set")
    shifts.add_argument("--domain", required=True, choices=["imagenetv2","imagenet_sketch","imagenet_a","imagenet_r"])
    shifts.add_argument("--encoder", required=True, choices=["dinov2_small","clip_vit_b16","clip_rn50"])
    shifts.add_argument("--device", default="cuda")
    shifts.add_argument("--batch-size", type=int, default=48)
    shifts.add_argument("--download", action="store_true")
    transfer = subs.add_parser("shift-transfer", help="Score the original Table 22 or 23 checkpoints on an independent domain")
    transfer.add_argument("--domain", required=True, choices=["imagenetv2","imagenet_sketch","imagenet_a","imagenet_r"])
    transfer.add_argument("--encoder", required=True, choices=["clip_vit_b16","clip_rn50"])
    transfer.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    transfer.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot","paper"])
    transfer.add_argument("--device", default="cpu")
    subs.add_parser("shift-study", help="Extract and evaluate all four full-class CLIP transfer domains on the GB10")
    extra_shift = subs.add_parser("esc-shift-transfer", help="Evaluate the original initialization trial on ImageNet-A and R")
    extra_shift.add_argument("--device",default="cuda")
    llama_text = subs.add_parser("imagenet-llama-text", help="Encode all 30,000 released ImageNet captions with OpenLLaMA-3B")
    llama_text.add_argument("--device",default="cuda")
    dino_support = subs.add_parser("shift-dino-support", help="Encode the original named ImageNet support or disjoint secondary photo rosters")
    dino_support.add_argument("--source",required=True,choices=["imagenet","supplemental"])
    dino_support.add_argument("--imagenet-root",help="Local ILSVRC image root containing train/<synset>/<filename>")
    dino_support.add_argument("--shots",type=int,nargs="+",choices=[1,2,4,8,16],default=[1,2,4,8,16])
    dino_support.add_argument("--device",default="cuda")
    dino_support.add_argument("--download",action="store_true")
    budget_study = subs.add_parser("shift-dino-budgets", help="Reconstruct the 2-, 4- and 8-shot DINOv2 transfer plots with disjoint public photos")
    budget_study.add_argument("--prepare-only", action="store_true")
    budget_study.add_argument("--profiles", nargs="+", choices=["pilot", "paper"], default=["pilot", "paper"])
    budget_study.add_argument("--feature-device", default="cuda")
    budget_study.add_argument("--fit-device", default="cpu")
    budget_study.add_argument("--stage", choices=["all", "image-only"], default="all")
    block_audit = subs.add_parser("audit-shift-checkpoints", help="Compare checkpointed native GB10 features with the original per-image vectors")
    block_audit.add_argument("--encoders", nargs="+", choices=["dinov2_small", "clip_vit_b16", "clip_rn50"],
                             default=["clip_vit_b16", "dinov2_small"])
    block_audit.add_argument("--device", default="cuda")
    subs.add_parser("audit-shift-budgets", help="Compare one through eight shots on the identical ImageNet photographs across all three source seeds")
    dino_fit = subs.add_parser("shift-dino-fit",help="Fit and select DINOv2/OpenLLaMA classifiers from a prepared ImageNet support directory")
    dino_fit.add_argument("--support-dir",required=True)
    dino_fit.add_argument("--shots",type=int,nargs="+",choices=[1,2,4,8,16],default=[1])
    dino_fit.add_argument("--profile", choices=["pilot","paper"],default="pilot")
    dino_fit.add_argument("--methods",nargs="+",choices=["unimodal","uml","uml_init"],default=["unimodal","uml","uml_init"])
    dino_fit.add_argument("--device",default="cuda")
    dino_eval = subs.add_parser("shift-dino-evaluate",help="Transfer selected DINOv2/OpenLLaMA heads to a whole held-out domain")
    dino_eval.add_argument("--support-dir",required=True)
    dino_eval.add_argument("--shots",type=int,nargs="+",choices=[1,2,4,8,16],default=[1])
    dino_eval.add_argument("--profile",choices=["pilot","paper"],default="pilot")
    dino_eval.add_argument("--domain",choices=["imagenetv2","imagenet_sketch","imagenet_a","imagenet_r"],required=True)
    dino_eval.add_argument("--device",default="cpu")
    subs.add_parser("shift-dino-study",help="Evaluate one-shot DINOv2 on all four held-out domains using disjoint supplemental photos")
    priors = subs.add_parser("shift-caption-prior", help="Score the same CLIP initialization before training and count changed external predictions")
    priors.add_argument("--domain", choices=["imagenetv2","imagenet_a","imagenet_r","imagenet_sketch"])
    priors.add_argument("--encoder", choices=["clip_vit_b16","clip_rn50"])
    grids = subs.add_parser("follow-shift-grids", help="Transfer each completed ImageNet validation grid to every prepared external target")
    grids.add_argument("--wait", action="store_true")
    bert_inputs = subs.add_parser("bert-vision-inputs",help="Index the raw ImageNet photographs for the Figure 7 language-to-vision comparison")
    bert_inputs.add_argument("--source",choices=["supplemental","imagenet"],required=True)
    bert_inputs.add_argument("--imagenet-root")
    bert = subs.add_parser("bert-vision",help="Reconstruct the frozen and 2,000-step staged BERT comparisons in Figure 7")
    bert.add_argument("--source",choices=["supplemental","imagenet"],required=True)
    bert.add_argument("--initializations",nargs="+",choices=["scratch","bert"],default=["scratch","bert"])
    bert.add_argument("--regimes",nargs="+",choices=["frozen","unfreeze_after_2000"],default=["frozen","unfreeze_after_2000"])
    bert.add_argument("--seeds",nargs="+",type=int,default=[1,2,3])
    bert.add_argument("--device",default="cuda")
    bert.add_argument("--microbatch",type=int,default=2)
    bert.add_argument("--check-update",action="store_true",help="Check patch gradients and the frozen BERT implementation on real training photographs")
    subs.add_parser("follow-bert-vision",help="Run the twelve supplemental Figure 7 fits after the priority Oxford Pets search")
    ox_aux = subs.add_parser("oxford-grid-uml",help="Fit independent Oxford Pets UML candidates for the three-rate Table 1 validation search")
    ox_aux.add_argument("--rates", type=float, nargs="+", choices=[.001,.01], default=[.001,.01])
    ox_aux.add_argument("--seeds", type=int, nargs="+", choices=[0,1,2], default=[0,1,2])
    ox_aux.add_argument("--after-image-grid", action="store_true")
    identified = subs.add_parser("oxford-identified-arm", help="Score a Table 1 arm once its learning-rate winner is fixed by the observed validation attempts")
    identified.add_argument("--method", choices=["unimodal","uml"], required=True)
    identified.add_argument("--device", default="cuda")
    arm = subs.add_parser("affect-table1-arm", help="Score a single completed three-seed public MultiBench arm")
    arm.add_argument("--dataset", required=True, choices=["mosi","mosei","ur_funny"])
    arm.add_argument("--profile", default="paper", choices=["pilot","paper"])
    arm.add_argument("--method", required=True, choices=["unimodal","uml"])
    arm.add_argument("--device", default="cuda")
    subs.add_parser("audit-mosei-splits", help="Verify all CMU-MOSEI segment IDs against the authors' original recording splits")
    subs.add_parser("oxford-table5-head", help="Apply the Table 5 downstream linear-probe grid to the six frozen Table 1 encoders")
    restarts = subs.add_parser("audit-multibench-resume", help="Compare interrupted and original training on real CMU-MOSI segments")
    restarts.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    aff_pairs=subs.add_parser("pair-affect-table1",help="Replay paired MultiBench segments and resample source videos where the release supplies their IDs")
    aff_pairs.add_argument("--datasets",nargs="+",choices=["mosi","mosei","ur_funny"],default=["mosi","ur_funny"])
    aff_pairs.add_argument("--profiles",nargs="+",choices=["pilot","paper"],default=["pilot"])
    aff_pairs.add_argument("--device",default="cuda")
    aff_pairs.add_argument("--wait",action="store_true")
    selection = subs.add_parser("mustard-selection",help="Replay three validation-selection rules and link all 690 MUStARD clips to their original shows")
    selection.add_argument("--download",action="store_true")
    selection.add_argument("--device",default="cuda")
    subs.add_parser("mustard-cpu-replay",help="Compare CPU and original CUDA decisions for the six unchanged MUStARD checkpoints")
    breeds = subs.add_parser("oxford-breed-evidence",help="Verify the official Oxford Pets breed and species labels and compare the paired Table 1 arms")
    breeds.add_argument("--download",action="store_true")
    pooling = subs.add_parser("oxford-patch-pooling",help="Replay the fixed Oxford Pets encoders with and without the class token in the mean readout")
    pooling.add_argument("--device",default="cuda")
    subs.add_parser("audit-esc-shift-transfer", help="Replay all ESC ImageNet-A and ImageNet-R predictions and export the five-domain comparison")
    shift_masks = subs.add_parser("audit-shift-labels",help="Check all ImageNet-A and R labels against their authors' evaluation code")
    shift_masks.add_argument("--download",action="store_true")
    subs.add_parser("imagenet-rn50-correspondence", help="Check named few-shot images against every shuffled RN50 training vector")
    subs.add_parser("imagenet-rn50-inputs", help="Build all 1,000 Table 22 classes with named, partition-matched replacement support")
    subs.add_parser("imagenet-rn50-text", help="Encode the 30,000 original ImageNet descriptions with the RN50 text encoder")
    rn_table = subs.add_parser("imagenet-rn50-table22", help="Run the alternate-support full-class ImageNet row of Table 22")
    rn_table.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    rn_table.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot"])
    rn_table.add_argument("--device", default="cpu")
    rn_table.add_argument("--prepare", action="store_true", help="Prepare the verified named support and caption features before fitting")
    vit_text = subs.add_parser("imagenet-vit-text", help="Encode the original 30,000 ImageNet CuPL descriptions")
    vit_text.add_argument("--device", default="cuda")
    vit_table = subs.add_parser("imagenet-vit-table23", help="Run the 1,000-class Table 23 comparison on inferred public image support")
    vit_table.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    vit_table.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot"])
    vit_table.add_argument("--device", default="cpu")
    vit_table.add_argument("--prepare-text", action="store_true", help="Generate the ImageNet description cache on the GB10 before fitting")
    ox_norm = subs.add_parser("oxford-vit-normalization", help="Isolate the ImageNet release's unit-norm convention on native Oxford Pets inputs")
    ox_norm.add_argument("--device", default="cuda")
    subs.add_parser("audit-oxford-vit-normalization", help="Recompute all Oxford normalization decisions and paired intervals in double precision")
    subs.add_parser("oxford-normalization-components", help="Measure image and caption normalization separately on the original one-shot Oxford Pets splits")
    native_norm = subs.add_parser("native-clip-normalization", help="Test unit normalization in all original fixed-settings CLIP cohorts for Tables 22 and 23")
    native_norm.add_argument("--datasets", nargs="+", choices=PUBLIC_VISION, default=list(PUBLIC_VISION))
    native_norm.add_argument("--encoders", nargs="+", choices=["clip_vit_b16","clip_rn50"], default=["clip_vit_b16","clip_rn50"])
    native_norm.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4,8,16])
    norm_grid = subs.add_parser("native-normalization-grid", help="Repeat the 378-candidate search with normalized native CLIP features")
    norm_grid.add_argument("--datasets", nargs="+", choices=PUBLIC_VISION, default=["oxford_pets"])
    norm_grid.add_argument("--encoders", nargs="+", choices=["clip_vit_b16","clip_rn50"], default=["clip_vit_b16","clip_rn50"])
    norm_grid.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1])
    normalized_follow = subs.add_parser("follow-native-normalization-grids", help="Run matched normalized grids as original three-seed searches become available")
    normalized_follow.add_argument("--wait", action="store_true")
    subs.add_parser("esc-transfer-to-images", help="Evaluate the selected audio heads on ImageNet-ESC photographs")
    subs.add_parser("esc-figure-reference", help="Read and verify all 36 paired gains printed in Figures 36–38")
    v2 = subs.add_parser("esc-imagenetv2", help="Evaluate the frozen image heads on the independent ImageNetV2 matched-frequency photographs")
    v2.add_argument("--extract", action="store_true", help="Encode the 270 photographs belonging to the ESC classes")
    v2.add_argument("--download", action="store_true", help="Fetch the authors' public archive before feature extraction")
    v2.add_argument("--device", default="cuda")
    v2.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot","paper"])
    v2.add_argument("--wait", action="store_true", help="Apply each newly audited image cohort until every requested condition is scored")
    initial = subs.add_parser("esc-initialization-trial", help="Change only the initial three-modality classifier weights and evaluate the registered sketch endpoint")
    initial.add_argument("--device", default="cuda", help="Device for frozen sketch feature extraction")
    initial.add_argument("--download", action="store_true", help="Download the checksum-pinned ImageNet-Sketch archive")
    initial.add_argument("--train-only", action="store_true", help="Fit all fifteen control and treatment pairs before evaluating the holdout")
    subs.add_parser("audit-esc-initialization", help="Replay all fitted decisions, compare the initial weights and measure sensitivity to duplicate sketches")
    subs.add_parser("esc-initialization-grid", help="Compare the original and text-initialized three-modality heads after separate 12-setting validation searches")
    subs.add_parser("audit-esc-initialization-grid", help="Replay all validation-selected heads in double precision and repeat sketch scoring on distinct files")
    esc_inputs = subs.add_parser("esc-dino-inputs", help="Prepare the DINOv2-S/14 photo rosters for Figures 6 and 36")
    esc_inputs.add_argument("--source", choices=["supplemental", "imagenet"], default="supplemental")
    esc_inputs.add_argument("--imagenet-root")
    esc_inputs.add_argument("--device", default="cuda")
    esc_dino = subs.add_parser("esc-dino", help="Fit the unaligned audio and image comparisons in Figures 6 and 36")
    esc_dino.add_argument("--source", choices=["supplemental", "imagenet"], default="supplemental")
    esc_dino.add_argument("--targets", nargs="+", choices=["audio", "image"], default=["audio", "image"])
    esc_dino.add_argument("--subsets", nargs="+", type=int, choices=[19, 27], default=[19, 27])
    esc_dino.add_argument("--shots", nargs="+", type=int, choices=[1, 2, 4], default=[1, 2, 4])
    esc_dino.add_argument("--profile", choices=["pilot", "paper"], default="pilot")
    esc_dino.add_argument("--device", default="cpu")
    subs.add_parser("follow-esc-dino-validation", help="Run the full Figure 6 and 36 validation searches when the fixed fits and source controls are ready")
    replay_esc = subs.add_parser("audit-esc-dino", help="Independently replay unaligned ESC winners and class-paired comparisons in float64")
    replay_esc.add_argument("--source", choices=["supplemental", "imagenet"], default="supplemental")
    replay_esc.add_argument("--profiles", nargs="+", choices=["pilot", "paper"], default=["pilot", "paper"])
    replay_esc.add_argument("--wait", action="store_true")
    tri = subs.add_parser("esc-three-modal", help="Train all four arms of Tables 25 and 26 with alternate ImageNet support")
    tri.add_argument("--targets", nargs="+", choices=["image","audio"], default=["image","audio"])
    tri.add_argument("--subsets", nargs="+", type=int, choices=[19,27], default=[19,27])
    tri.add_argument("--shots", nargs="+", type=int, choices=[1,2,4], default=[1,2,4])
    tri.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot"])
    tri_check = subs.add_parser("audit-esc-three-modal", help="Replay the saved heads and compare all three modalities with each pair")
    subs.add_parser("esc-select-pairs", help="Compare the three-modality models with the two-modality pair chosen on validation")
    tri_check.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot","paper"])
    tri_check.add_argument("--wait", action="store_true", help="Audit each experiment as its sixty checkpoints complete")
    data_check = subs.add_parser("audit-inputs", help="Verify Tables 3 and 4 against the raw files and examine identical Table 1 inputs")
    data_check.add_argument("--parts", nargs="+", choices=["table3","table4","table1"], default=["table4","table1","table3"])
    data_check.add_argument("--pdf", help="Path to the original arXiv v1 PDF")
    data_check.add_argument("--device", default="cuda", help="Device for the Table 4 caption encoder")
    dup_check = subs.add_parser("table21-duplicates", help="Re-evaluate the full-data CLIP heads on distinct unseen image files")
    dup_check.add_argument("--profiles", nargs="+", choices=["pilot","paper"], default=["pilot","paper"])
    clip_ft = subs.add_parser("clip-finetune", help="Reproduce Table 20 from the original RN50 weights and raw images")
    clip_ft.add_argument("--datasets", choices=PUBLIC_VISION, nargs="+", default=["oxford_pets"])
    clip_ft.add_argument("--methods", choices=["unimodal","uml","uml_init"], nargs="+", default=["unimodal","uml","uml_init"])
    clip_ft.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    clip_ft.add_argument("--device", default="cuda")
    clip_ft.add_argument("--check-updates", action="store_true", help="Verify released logits and a real image-plus-text training update")
    gauss.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    gauss.add_argument("--steps", type=int, default=500)
    gauss.add_argument("--device", default="cpu")
    neurons = subs.add_parser("neurons", help="Reconstruct the MUStARD activation-correlation analysis over 30 epochs")
    neurons.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    neurons.add_argument("--device", default="cuda")
    subs.add_parser("neuron-figures", help="Re-train the three MUStARD neuron probes and compare Figures 10, 11 and 40 on every split")
    subs.add_parser("clip-prototypes", help="Test the fixed support-prototype correction on both one-shot CLIP encoders")
    subs.add_parser("audit-clip-prototypes", help="Independently reconstruct every CLIP transfer decision from official supports and weights in CPU float64")
    prompt_check = subs.add_parser("audit-prompts",help="Check the nested captions and replay the validation and test predictions in Figures 33–35")
    prompt_check.add_argument("--studies",nargs="+",choices=["counts","granularity"],default=["counts","granularity"])
    prompt_check.add_argument("--shots",nargs="+",type=int,choices=[1,2,4,8,16],default=[1,2,4,8,16])
    prompt_check.add_argument("--profile",choices=["pilot","paper"],default="pilot")
    subs.add_parser("ratio-figures",help="Replay the Oxford Pets budget grids and compare the 60 plotted bands in Figures 8 and 9")
    appendix_budgets = subs.add_parser("appendix-ratio",help="Extend an appendix figure to its full printed range of caption counts")
    appendix_budgets.add_argument("--figure",type=int,choices=range(16,32),required=True)
    budget_audit = subs.add_parser("audit-budget",help="Reconstruct appendix slopes and image-paired uncertainty from saved test decisions")
    budget_audit.add_argument("--figures",type=int,nargs="+",choices=range(16,32),required=True)
    ratios = subs.add_parser("ratio", help="Appendix E.4 image and caption budgets with DINOv2 and OpenLLaMA")
    ratios.add_argument("--dataset", default="oxford_pets")
    ratios.add_argument("--seeds", type=int, nargs="+", default=[1,2,3])
    ratios.add_argument("--device", default="cuda")
    ratios.add_argument("--encoder", choices=["dino","clip_rn50"], default="dino")
    ratios.add_argument("--head", choices=["text","random"], default="text")
    ratios.add_argument("--feature-device", help="Device for the original CLIP feature cache, defaults to the training device")
    trial = subs.add_parser("projection-trial", help="Compare the locked ridge initialization with otherwise identical UML")
    proto = subs.add_parser("prototype-trial", help="Compare the fixed UML and image-prototype combination on official few-shot splits")
    proto.add_argument("--datasets", nargs="+", choices=PUBLIC_VISION, default=PUBLIC_VISION)
    proto.add_argument("--shots", nargs="+", type=int, choices=[1, 2, 4], default=[1, 2, 4])
    proto.add_argument("--profile", choices=["pilot", "paper"], default="pilot")
    proto.add_argument("--device", default="cuda")
    proto_audit = subs.add_parser("audit-prototypes", help="Check saved prototype predictions and independently replayed baselines")
    proto_audit.add_argument("--profile", choices=["pilot", "paper"], default="pilot")
    backbone = subs.add_parser("backbone-probes", help="Reproduce the alternate frozen vision backbones in Appendix E")
    backbone.add_argument("--dataset", required=True, choices=PUBLIC_VISION)
    backbone.add_argument("--backbone", required=True, choices=OTHER_BACKBONES)
    backbone.add_argument("--shots", type=int, nargs="+", choices=[1, 2, 4, 8, 16, -1], default=[1, 2, 4, 8, 16, -1])
    backbone.add_argument("--profile", choices=["pilot", "paper"], default="pilot")
    backbone.add_argument("--device", default="cuda")
    tune_backbone = subs.add_parser("backbone-tuning",help="Fully fine-tune the three additional DINO image backbones in Tables 6, 7 and 9")
    tune_backbone.add_argument("--dataset",choices=PUBLIC_VISION,default="oxford_pets")
    tune_backbone.add_argument("--backbones",nargs="+",choices=["dino_b16","dino_b8","dinov2_b14"],default=["dino_b16","dino_b8","dinov2_b14"])
    tune_backbone.add_argument("--methods",nargs="+",choices=["unimodal","uml","uml_init"],default=["unimodal","uml","uml_init"])
    tune_backbone.add_argument("--profile",choices=["pilot","paper"],default="pilot")
    tune_backbone.add_argument("--check-updates",action="store_true",help="Compare gradients with the native model on four actual images and captions per encoder")
    tune_backbone.add_argument("--device",default="cuda")
    trial.add_argument("--datasets", nargs="+", default=["oxford_pets","dtd","caltech101","oxford_flowers","ucf101","fgvc_aircraft","stanford_cars","food101","sun397"])
    trial.add_argument("--device", default="cuda")
    trial.add_argument("--wait-for-features", action="store_true")
    geom = subs.add_parser("geometry", help="Measure Figure 44–47 margins, cluster indices and prototype products")
    geom.add_argument("--dataset", default="sun397")
    geom.add_argument("--shots", type=int, nargs="+", choices=[1,2,4,8,16], default=[1,2,4])
    geom.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    geom.add_argument("--wait-for-reports", action="store_true")
    compare_geom = subs.add_parser("compare-geometry", help="Compare Figures 44–47 with complete five-shot-count SUN397 geometry results")
    compare_geom.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    heatmap = subs.add_parser("figure47", help="Measure the row-wise alignment in the published heatmap and all eligible SUN397 classifiers")
    heatmap.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    audio = subs.add_parser("audio", help="Audio and unpaired text in Figure 6 and Appendix E.13.3 on five ESC folds")
    audio.add_argument("--encoder", choices=["audioclip","openllama"], default="audioclip")
    audio.add_argument("--text-device", help="Device for frozen OpenLLaMA extraction, defaults to the training device")
    audio.add_argument("--subsets", type=int, nargs="+", choices=[19,27], default=[19,27])
    audio.add_argument("--shots", type=int, nargs="+", choices=[1,2,4], default=[1,2,4])
    audio.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    audio.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    audio.add_argument("--device", default="cuda")
    audio_audit = subs.add_parser("audit-audio", help="Rebuild the ESC-50 fold assignments and replay the Table 25 audio probes")
    audio_audit.add_argument("--subsets", type=int, nargs="+", choices=[19,27], default=[19,27])
    audio_audit.add_argument("--shots", type=int, nargs="+", choices=[1,2,4], default=[1,2,4])
    audio_audit.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    fig6 = subs.add_parser("figure6", help="Verify unaligned audio probes and compare against the printed Figure 6 bars")
    fig6.add_argument("--subsets", type=int, nargs="+", choices=[19,27], default=[19,27])
    fig6.add_argument("--shots", type=int, nargs="+", choices=[1,2,4], default=[1,2,4])
    fig6.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    subs.add_parser("audio-capacity", help="Match the acoustic projection and head capacity of the Figure 6 one-shot ESC-27 UML model")
    setup_audio = subs.add_parser("compare-audio-setups", help="Compare the text gains on the identical target recordings in Figures 6 and 38")
    setup_audio.add_argument("--subsets", type=int, nargs="+", choices=[19,27], default=[19,27])
    setup_audio.add_argument("--shots", type=int, nargs="+", choices=[1,2,4], default=[1,2,4])
    setup_audio.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    audio_proto = subs.add_parser("audio-prototypes", help="Transfer the locked support-prototype rule to audited ESC-50 acoustic classifiers")
    audio_proto.add_argument("--subsets", type=int, nargs="+", choices=[19,27], default=[19,27])
    audio_proto.add_argument("--shots", type=int, nargs="+", choices=[1,2,4], default=[1,2,4])
    audio_proto.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    audio_proto.add_argument("--wait", action="store_true", help="Score each cell as its independent baseline verification finishes")
    subs.add_parser("report", help="Write paper comparisons, per-seed CSVs and the pilot figure")
    ssl_audit = subs.add_parser("audit-ssl", help="Replay three-seed Table 1 patch/token classifiers")
    ssl_audit.add_argument("--datasets", nargs="+", choices=["oxford_pets","dtd","ucf101"],default=["oxford_pets","dtd","ucf101"])
    ssl_audit.add_argument("--methods", nargs="+", choices=["unimodal","uml"],default=["unimodal","uml"])
    ssl_audit.add_argument("--profile", choices=["pilot","lr-grid"], default="pilot")
    ssl_audit.add_argument("--epochs", type=int, default=100)
    ssl_audit.add_argument("--wait", action="store_true")
    ssl_audit.add_argument("--device", default="cuda")
    ratio_ft = subs.add_parser("finetune-ratio", help="Train SUN397's full vision encoder at the Table 28 text-to-image batch ratios")
    ratio_ft.add_argument("--ratios",type=float,nargs="+",choices=[.25,.5,1.,2.,4.],default=[1.,.25,.5,2.,4.])
    ratio_ft.add_argument("--methods",nargs="+",choices=["uml","uml_init"],default=["uml","uml_init"])
    ratio_ft.add_argument("--device",default="cuda")
    ratio_ft.add_argument("--check-updates",action="store_true",help="Check a real image update and text update without scoring a benchmark")
    subs.add_parser("provenance", help="Archive exact local sources and installed package versions")
    subs.add_parser("status", help="Show completed checkpoints, three-seed reports and current local jobs")
    recovery = subs.add_parser("resume", help="Restore the local workstation's unfinished user services after a restart")
    recovery.add_argument("--staged", action="store_true", help="Give Oxford Pets the GB10 first and run one remaining CPU and one accelerator experiment at a time")
    subs.add_parser("staged-work", help="Supervise the staged recovery of the existing benchmark and appendix jobs")
    suite = subs.add_parser("vision-suite", help="Run all selected datasets and refresh reports after each shot count")
    suite.add_argument("--datasets", nargs="+", required=True)
    suite.add_argument("--shots", nargs="+", type=int, choices=[1,2,4,8,16,-1], default=[1,2,4])
    suite.add_argument("--seeds", nargs="+", type=int, default=[1,2,3])
    suite.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    suite.add_argument("--device", default="cuda")
    suite.add_argument("--prepare", action="store_true")
    suite.add_argument("--resume", action="store_true",
                       help="Reuse verified completed reports and existing compatible feature caches")
    args = parser.parse_args()
    if args.command == "prototype-holdout":
        if not args.audit_only:
            from reproduction.prototype_holdout import run
            run(args.datasets, args.device, args.prepare_only)
        if not args.prepare_only:
            from reproduction.holdout_audit import run as audit
            audit(args.datasets, args.device)
            from reproduction.report import report
            report()
    if args.command == "language-encoders":
        from reproduction.language_study import run
        if len(set(args.shots)) != len(args.shots):
            parser.error("Use distinct shot counts")
        run(args.encoder, args.shots, args.profile, args.device, args.feature_device)
    if args.command == "language-features":
        import torch
        from reproduction.common import resolve_device
        from reproduction.language_features import extract
        device = resolve_device(args.device)
        for name in args.encoders:
            features, meta, path = extract(name, device)
            print(f"{name}: {meta['config']['rows']} verified captions in {path}", flush=True)
            del features
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if args.command == "unrelated-text":
        from reproduction.unrelated import run
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.shots)) != len(args.shots):
            parser.error("Use distinct seeds and shot counts")
        run(args.shots, args.seeds, args.device, args.profile)
    if args.command == "audit-unrelated":
        from reproduction.unrelated_audit import run
        run(args.shots,args.profile,args.device)
    if args.command == "prompt-study":
        from reproduction.prompts import run
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.shots)) != len(args.shots):
            parser.error("Choose distinct seeds and shot counts")
        run(args.study, args.shots, args.seeds, args.profile, args.device, args.feature_device)
    if args.command == "check-pooling":
        from reproduction.pooling import run
        from reproduction.report import report
        run(args.device)
        report()
    if args.command == "check-curriculum":
        from reproduction.audit import curriculum
        from reproduction.report import report
        curriculum(args.device)
        report()
    if args.command == "audit-paper-results":
        from reproduction.paper_checks import run
        run(args.wait)
    if args.command == "follow-prototypes":
        from reproduction.paper_checks import follow_prototypes
        follow_prototypes(args.wait)
    if args.command == "audit-multibench":
        from reproduction.audit import multibench
        multibench(args.dataset, args.profile, args.warm_modality, args.seeds, args.device)
    if args.command == "batch-ratio":
        from reproduction.batch_ratio import run
        if len(args.seeds) != len(set(args.seeds)):
            parser.error("Use distinct seeds")
        run(args.shots, args.seeds, args.device)
    if args.command == "audit-table2":
        from reproduction.audit import run
        run(args.datasets, args.shots, args.profile, args.device, args.wait_for_reports)
    if args.command == "audit-clip-full":
        from reproduction.clip_audit import run
        run(args.datasets, args.profile)
        from reproduction.common import OUT
        if (OUT/"appendix-inputs/table3/summary.json").is_file():
            from reproduction.duplicate_sensitivity import run as compare_distinct
            compare_distinct([args.profile])
    if args.command == "audit-clip-fewshot":
        from reproduction.clip_fewshot_audit import run
        run(args.datasets, args.encoders, args.shots, args.profile, args.device, args.resume)
        if args.profile=="paper" and args.device=="original" and "clip_rn50" in args.encoders and 2 in args.shots:
            from reproduction.aligned import PAIRS
            from reproduction.decision_pairs import run as check_pairs
            check_pairs([ds for ds in args.datasets if ds in PAIRS], args.profile)
        from reproduction.report import report
        report()
    if args.command == "decision-figures":
        from reproduction.decision_pairs import run
        run(args.datasets,args.profile)
        from reproduction.report import report
        report()
    if args.command == "aligned-vision":
        from reproduction.aligned import run
        from reproduction.queue import DATASETS
        if any(ds not in DATASETS for ds in args.datasets) or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use a public Table 2 dataset and distinct seeds")
        if -1 in args.shots and args.encoders != ["clip_rn50"]:
            parser.error("Table 21 lists full-data probes for CLIP ResNet-50 only")
        run(args.datasets, args.encoders, args.shots, args.seeds, args.profile, args.device, args.feature_device)
    if args.command == "resume":
        if args.staged:
            from reproduction.staged_recovery import restore
            restore()
        else:
            from reproduction.services import resume
            resume()
    if args.command == "staged-work":
        from reproduction.staged_recovery import supervise
        supervise()
    if args.command == "projection-trial":
        from reproduction.projection import DATASETS, run
        if any(ds not in DATASETS for ds in args.datasets):
            parser.error("Use a Table 2 dataset for the projection trial")
        run(args.datasets, args.device, args.wait_for_features)
    if args.command == "prototype-trial":
        from reproduction.prototypes import run
        run(args.datasets, args.shots, args.profile, args.device)
    if args.command == "audit-prototypes":
        from reproduction.prototype_audit import run
        run(args.profile)
    if args.command == "backbone-probes":
        from reproduction.backbones import run
        run(args.dataset, args.backbone, args.shots, args.profile, args.device)
    if args.command == "geometry":
        from reproduction.geometry import run
        run(args.dataset, args.shots, args.profile, args.wait_for_reports)
    if args.command == "compare-geometry":
        from reproduction.geometry_comparison import run
        run(args.profile)
        from reproduction.heatmap_alignment import run as compare_heatmap
        compare_heatmap(args.profile)
        from reproduction.report import report
        report()
    if args.command == "figure47":
        from reproduction.heatmap_alignment import run
        run(args.profile)
        from reproduction.report import report
        report()
    if args.command == "ratio-figures":
        from reproduction.ratio_figures import run
        run()
        from reproduction.report import report
        report()
    if args.command == "appendix-ratio":
        from reproduction.ratio_appendix import run
        run(args.figure)
        from reproduction.ratio_budget_audit import audit
        audit(args.figure)
    if args.command == "audit-budget":
        from reproduction.ratio_budget_audit import audit
        for figure in args.figures:
            audit(figure)
    if args.command == "ratio":
        from reproduction.ratio import run
        if len(args.seeds) != len(set(args.seeds)):
            parser.error("Use distinct seeds")
        run(args.dataset, args.seeds, args.device, args.encoder, args.feature_device, args.head)
    if args.command == "status":
        from reproduction.status import show
        show()
    if args.command == "ssl-vision":
        if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive epochs and distinct seeds")
        if args.profile == "lr-grid":
            from reproduction.ssl_grid import run
            run(args.dataset, args.seeds, args.epochs, args.device)
        else:
            from reproduction.ssl_vision import run
            run(args.dataset, args.seeds, args.profile, args.epochs, args.device)
    if args.command == "ssl-features":
        from reproduction.common import resolve_device
        from reproduction.ssl_tokens import load
        load(args.dataset, resolve_device(args.device))
    if args.command == "audio":
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Use distinct seeds")
        if args.encoder == "openllama":
            from reproduction.audio_unaligned import run
            run(args.subsets, args.shots, args.seeds, args.profile, args.device, args.text_device or args.device)
        else:
            from reproduction.audio import run
            run(args.subsets, args.shots, args.seeds, args.profile, args.device)
    if args.command == "audit-audio":
        from reproduction.audio_audit import run
        run(args.subsets, args.shots, args.profile)
    if args.command == "audio-prototypes":
        from reproduction.audio_prototypes import run
        run(args.subsets, args.shots, args.profile, args.wait)
    if args.command == "figure6":
        from reproduction.audio_figure_audit import run
        run(args.subsets, args.shots, args.profile)
        from reproduction.audio_prototype_report import completed as aligned_audio
        from reproduction.audio_setup_comparison import run as compare_audio
        from reproduction.common import OUT
        available = aligned_audio(OUT,args.profile)
        for n in args.subsets:
            ready = [s for s in args.shots if (n,s) in available]
            if ready:
                compare_audio([n], ready, args.profile)
        from reproduction.report import report
        report()
    if args.command == "audio-capacity":
        from reproduction.audio_capacity import run
        run()
        from reproduction.report import report
        report()
    if args.command == "compare-audio-setups":
        from reproduction.audio_setup_comparison import run
        run(args.subsets, args.shots, args.profile)
        from reproduction.report import report
        report()
    if args.command == "audit-ssl":
        if args.wait:
            from reproduction.services import follow_ssl_audits
            follow_ssl_audits(args.datasets,args.methods,args.profile,args.epochs,args.device)
        else:
            from reproduction.ssl_audit import run
            run(args.datasets,args.methods,args.profile,args.epochs,False,args.device)
        if args.profile=="lr-grid" and args.epochs==100:
            from reproduction.common import OUT
            from reproduction.ssl_report import completed
            from reproduction.table1_pairs import METHODS, run as pair
            audited = completed(OUT,args.profile)
            ready = [ds for ds in args.datasets if all((ds,m) in audited for m in METHODS)]
            if ready:
                pair(ready,args.device,False,args.profile)
    if args.command == "finetune-ratio":
        from reproduction.replay import original_joint_trainer
        original_joint_trainer().run(args.ratios,args.methods,args.device,args.check_updates)
    if args.command == "neurons":
        from reproduction.neurons import run
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Use distinct seeds")
        run(args.seeds, args.device)
    if args.command == "neuron-figures":
        from reproduction.neuron_figures import run
        from reproduction.report import report
        run()
        report()
    if args.command == "clip-prototypes":
        from reproduction.clip_prototypes import run
        from reproduction.report import report
        run()
        report()
    if args.command == "audit-clip-prototypes":
        from reproduction.clip_prototype_audit import run
        from reproduction.report import report
        run()
        report()
    if args.command == "audit-prompts":
        from reproduction.prompt_audit import run
        from reproduction.report import report
        run(args.studies,args.shots,args.profile)
        report()
    if args.command == "backbone-tuning":
        from reproduction.backbone_tuning import run
        run(args.dataset,args.backbones,args.methods,args.profile,args.device,args.check_updates)
    if args.command == "finetune":
        from reproduction.full_finetune import run
        if args.max_steps <= 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive steps and distinct seeds")
        run(args.dataset,args.seeds,args.methods,args.profile,args.device,args.max_steps)
    if args.command == "text-tuning":
        from reproduction import text_tuning
        from reproduction.common import resolve_device
        device = resolve_device(args.device)
        for dataset in args.datasets:
            if args.check_updates:
                text_tuning.check_update(dataset, device)
            else:
                text_tuning.run(dataset, args.methods, args.seeds, device)
                from reproduction.text_tuning_report import compare_completed
                compare_completed(dataset)
    if args.command == "provenance":
        from reproduction.provenance import record
        record()
    if args.command == "vision-suite":
        from reproduction.suite import run_suite
        run_suite(args.datasets,args.shots,args.seeds,args.profile,args.device,args.prepare,args.resume)
    if args.command == "report":
        from reproduction.common import OUT, run_lock
        with run_lock(OUT / "reports/render"):
            from reproduction.report import render_report
            render_report()
    if args.command == "figure39":
        from reproduction.gaussian_curve import simulate
        simulate()
        from reproduction.report import report
        report()
    if args.command == "pair-table1":
        if args.wait:
            from reproduction.services import follow_table1_pairs
            follow_table1_pairs(args.datasets,args.vision_profile,args.device)
        else:
            from reproduction.table1_pairs import run
            run(args.datasets, args.device,False,args.vision_profile)
    if args.command == "table1-readout":
        from reproduction.table1_readout import run
        from reproduction.report import report
        datasets = args.datasets or (["oxford_pets"] if args.vision_profile == "lr-grid" else ["mustard", "oxford_pets"])
        run(datasets, args.device, args.audit_only, args.vision_profile)
        report()
    if args.command == "table1-raw-control":
        from reproduction.vision_readout_transfer import run
        from reproduction.report import report
        for dataset in args.datasets:
            result = run(dataset, args.device)
            print(f"{dataset}: raw {result['raw_pct']:.2f}%, fixed image-only {result['original_pct']:.2f}%")
        report()
    if args.command == "follow-oxford-readout":
        from reproduction.services import follow_oxford_readout
        follow_oxford_readout()
    if args.command == "audit-inputs":
        from pathlib import Path
        from reproduction import appendix_inputs as audit_inputs
        from reproduction.common import resolve_device
        from reproduction.report import report
        pdf = Path(args.pdf) if args.pdf else audit_inputs.PDF
        for part in args.parts:
            if part=="table3":
                audit_inputs.check_images(pdf)
            elif part=="table4":
                audit_inputs.check_captions(pdf,resolve_device(args.device))
            else:
                audit_inputs.check_table1_inputs()
        report()
    if args.command == "table21-duplicates":
        from reproduction.duplicate_sensitivity import run
        from reproduction.report import report
        run(args.profiles)
        report()
    if args.command == "oxford-readout-reference":
        from reproduction.oxford_readout_reference import run
        from reproduction.report import report
        run()
        report()
    if args.command == "imagenet-esc-inputs":
        from datetime import datetime, timezone
        from pathlib import Path
        from reproduction.common import file_hash, run_lock, save_json
        from reproduction.esc_three_audit import PROTOCOL
        from reproduction.imagenet_embeddings import DEST, prepare
        prepare(args.download)
        with run_lock(DEST/"registration"):
            marker = DEST/"readout-registration.json"
            if not marker.exists() and not (DEST/"three-modal").exists():
                save_json(marker,dict(protocol_sha256=file_hash(PROTOCOL),utc=datetime.now(timezone.utc).isoformat(),
                          primary_summary_exists=False,inputs_sha256=file_hash(DEST/"inputs/summary.json"),
                          baseline_runner_sha256=file_hash(Path(__file__).parent/"reproduction/esc_three_modal.py")))
    if args.command == "imagenet-vit-inputs":
        from reproduction.imagenet_vit_inputs import run
        run(args.download)
    if args.command == "shift-features":
        import torch
        from reproduction.shift_checkpoints import extract
        torch.set_num_threads(2)
        extract(args.domain, args.encoder, args.device, args.batch_size, args.download)
    if args.command == "shift-transfer":
        from reproduction.shift_evaluation import run
        run(args.domain, args.encoder, args.shots, args.profiles, args.device)
    if args.command == "shift-study":
        from reproduction.shift_checkpoints import study
        study()
    if args.command == "esc-shift-transfer":
        from reproduction.esc_shift_transfer import run
        run(args.device)
    if args.command == "imagenet-llama-text":
        from reproduction.imagenet_llama import prepare
        prepare(args.device)
    if args.command == "audit-shift-budgets":
        from reproduction.common import OUT
        from reproduction.shift_common_test import run
        from reproduction.report import report
        run(OUT)
        report()
    if args.command == "audit-shift-checkpoints":
        from reproduction.shift_checkpoint_audit import run
        run(args.encoders, args.device)
    if args.command == "shift-dino-budgets":
        if args.prepare_only:
            from reproduction.shift_budget_inputs import prepare
            prepare(args.feature_device)
        else:
            from reproduction.shift_budgets import study
            study(args.profiles, args.feature_device, args.fit_device, args.stage)
    if args.command == "shift-dino-support":
        from reproduction.shift_support import prepare
        prepare(args.source,args.device,args.download,args.imagenet_root,args.shots)
    if args.command == "shift-dino-fit":
        from reproduction.shift_dino import fit
        from pathlib import Path
        fit(Path(args.support_dir).resolve(),args.shots,args.profile,args.methods,args.device)
    if args.command == "shift-dino-evaluate":
        from reproduction.shift_dino import evaluate
        from pathlib import Path
        evaluate(Path(args.support_dir).resolve(),args.domain,args.shots,args.profile,args.device)
    if args.command == "shift-dino-study":
        from reproduction.shift_dino import study
        study()
    if args.command=="shift-caption-prior":
        import torch
        from reproduction import shift_caption_prior, shift_follow
        torch.set_num_threads(2)
        for domain in ([args.domain] if args.domain else shift_follow.DOMAINS):
            for encoder in ([args.encoder] if args.encoder else shift_follow.SOURCE):
                shift_caption_prior.audit(domain, encoder)
    if args.command=="follow-shift-grids":
        from reproduction.shift_follow import run
        run(args.wait)
    if args.command=="bert-vision-inputs":
        from reproduction.bert_vision_data import prepare
        prepare(args.source,args.imagenet_root)
    if args.command=="bert-vision":
        from reproduction import bert_vision_run
        if not 1<=args.microbatch<=64 or len(set(args.seeds))!=len(args.seeds):
            parser.error("Use a microbatch from 1 to 64 and distinct training seeds")
        if args.check_update:
            bert_vision_run.check(args.source,args.initializations,args.device,args.microbatch)
        else:
            bert_vision_run.run(args.source,args.initializations,args.regimes,args.seeds,args.device,args.microbatch)
        from reproduction.report import report
        report()
    if args.command=="follow-bert-vision":
        from reproduction.services import follow_bert_vision
        follow_bert_vision()
    if args.command == "oxford-identified-arm":
        from reproduction.ssl_identified_arm import compare_fixed, run
        from reproduction.report import report
        from reproduction.common import OUT
        result = run(args.method, args.device)
        if result:
            compare_fixed(OUT, args.method, result)
            print(f"{args.method} selected LR {result['selected_lr']:g}, mean test {result['mean_test_pct']:.2f}%")
            report()
        else:
            print(f"Outstanding validation results can still change the {args.method} learning-rate winner")
    if args.command=="oxford-grid-uml":
        from reproduction.oxford_grid import fit_auxiliary_settings
        fit_auxiliary_settings(args.rates, args.seeds, args.after_image_grid)
    if args.command == "affect-table1-arm":
        from reproduction.affect_arm import run
        from reproduction.report import report
        result = run(args.dataset, args.profile, args.method, args.device)
        if result:
            print(f"{args.dataset} {args.profile} {args.method} scored {result['mean_test_pct']:.2f}% across three seeds")
            report()
        else:
            print(f"Validation candidates are still pending for {args.dataset} {args.profile} {args.method}")
    if args.command == "audit-mosei-splits":
        from reproduction.mosei_sources import run
        from reproduction.report import report
        result = run()
        for row in result["splits"]:
            print(f"{row['split']}: {row['retained_segments']} retained segments across {row['retained_recordings']} original recordings")
        report()
    if args.command == "audit-multibench-resume":
        from reproduction.multibench_resume import audit
        results = audit(args.device)
        print(f"{len(results)} interrupted trajectories reproduced their original loss, weights, held-out features and predictions")
    if args.command == "oxford-table5-head":
        from reproduction.oxford_table5 import run
        from reproduction.oxford_table5_replay import run as replay
        from reproduction.common import OUT
        from reproduction.report import report
        run()
        replay(OUT)
        report()
    if args.command=="pair-affect-table1":
        if args.wait:
            from reproduction.services import follow_affect_pairs
            follow_affect_pairs(args.datasets,args.profiles,args.device)
        else:
            from reproduction.affect_pairs import run
            run(args.datasets,args.profiles,args.device)
    if args.command=="audit-esc-shift-transfer":
        from reproduction.esc_shift_evidence import run
        run()
    if args.command=="mustard-selection":
        from reproduction.mustard_selection import run
        from reproduction.report import report
        run(args.download,args.device)
        report()
    if args.command=="mustard-cpu-replay":
        from reproduction.mustard_device import run
        from reproduction.report import report
        run()
        report()
    if args.command=="oxford-breed-evidence":
        from reproduction.oxford_breeds import run
        from reproduction.report import report
        run(args.download)
        report()
    if args.command=="oxford-patch-pooling":
        from reproduction.oxford_pooling import run
        from reproduction.report import report
        run(args.device)
        report()
    if args.command=="audit-shift-labels":
        from reproduction.shift_masks import run
        run(args.download)
    if args.command == "imagenet-rn50-correspondence":
        from reproduction.imagenet_rn50_correspondence import run
        from reproduction.report import report
        run()
        report()
    if args.command == "imagenet-rn50-inputs":
        from reproduction.imagenet_rn50_inputs import prepare
        prepare()
    if args.command == "imagenet-rn50-text":
        from reproduction.imagenet_rn50_table import prepare_text
        prepare_text()
    if args.command == "imagenet-rn50-table22":
        from reproduction.imagenet_rn50_table import prepare_text, run
        if args.prepare:
            from reproduction.imagenet_rn50_inputs import prepare
            prepare()
            prepare_text()
        run(args.shots,args.profiles,args.device)
    if args.command == "imagenet-vit-text":
        from reproduction.imagenet_vit_table import encode_text
        encode_text(args.device)
    if args.command == "imagenet-vit-table23":
        from reproduction.imagenet_vit_table import encode_text, run
        if args.prepare_text:
            encode_text("cuda")
        run(args.shots, args.profiles, args.device)
    if args.command == "oxford-vit-normalization":
        from reproduction.vit_normalization_control import run
        from reproduction.oxford_norm_audit import run as replay
        from reproduction.report import report
        run(args.device)
        replay()
        report()
    if args.command == "audit-oxford-vit-normalization":
        from reproduction.oxford_norm_audit import run
        from reproduction.report import report
        run()
        report()
    if args.command == "oxford-normalization-components":
        from reproduction.oxford_norm_components import run
        from reproduction.report import report
        run()
        report()
    if args.command == "native-clip-normalization":
        from reproduction.native_clip_normalization import run
        run(args.datasets, args.encoders, args.shots)
    if args.command == "native-normalization-grid":
        from reproduction.native_norm_grid import run
        run(args.datasets, args.encoders, args.shots)
    if args.command == "follow-native-normalization-grids":
        from reproduction.services import follow_native_normalization_grids
        follow_native_normalization_grids(args.wait)
    if args.command == "esc-transfer-to-images":
        from reproduction.esc_image_transfer import run
        from reproduction.report import report
        run()
        report()
    if args.command == "esc-figure-reference":
        from reproduction.esc_figure_comparison import run
        from reproduction.report import report
        run()
        report()
    if args.command == "esc-imagenetv2":
        import time
        from reproduction.esc_v2_holdout import DEST, extract, score
        from reproduction.report import report
        if args.extract or args.download:
            extract(args.device,args.download)
        while True:
            score(args.profiles)
            if not args.wait or all((DEST/p/f"image-{n}-{k}shot/summary.json").is_file()
                                    for p in args.profiles for n in (19,27) for k in (1,2,4)):
                break
            time.sleep(30)
        report()
    if args.command == "esc-initialization-trial":
        from reproduction import esc_initialization, esc_initialization_holdout
        esc_initialization.train()
        if not args.train_only:
            esc_initialization_holdout.extract(args.device,args.download)
            esc_initialization_holdout.score()
            from reproduction.esc_initialization_audit import run
            run()
            from reproduction.report import report
            report()
    if args.command == "audit-esc-initialization":
        from reproduction.esc_initialization_audit import run
        from reproduction.report import report
        run()
        report()
    if args.command == "esc-initialization-grid":
        from reproduction.esc_initialization_grid import run
        from reproduction.esc_grid_replay import run as replay
        from reproduction.report import report
        run()
        replay()
        report()
    if args.command == "audit-esc-initialization-grid":
        from reproduction.esc_grid_replay import run
        from reproduction.report import report
        run()
        report()
    if args.command == "esc-dino-inputs":
        from reproduction.esc_dino_inputs import prepare
        prepare(args.source, args.imagenet_root, args.device)
    if args.command == "esc-dino":
        from reproduction.esc_dino import run
        run(args.source, args.targets, args.subsets, args.shots, args.profile, args.device)
    if args.command == "follow-esc-dino-validation":
        from reproduction.services import follow_esc_dino_validation
        follow_esc_dino_validation()
    if args.command == "audit-esc-dino":
        if args.wait:
            from reproduction.services import follow_esc_dino_audits
            follow_esc_dino_audits(args.source, args.profiles)
        else:
            from reproduction.esc_dino_audit import run
            from reproduction.report import report
            run(args.source, args.profiles)
            report()
    if args.command == "esc-three-modal":
        from reproduction.esc_three_modal import run
        from reproduction.report import report
        run(args.targets,args.subsets,args.shots,args.profiles)
        report()
    if args.command == "audit-esc-three-modal":
        from reproduction.esc_three_audit import run
        from reproduction.report import report
        run(args.profiles,args.wait)
        report()
    if args.command == "esc-select-pairs":
        from reproduction.common import OUT
        from reproduction.esc_pair_selection import run
        from reproduction.report import report
        run(OUT)
        report()
    if args.command == "clip-finetune":
        from reproduction import clip_finetune
        from reproduction.replay import original_joint_trainer
        clip_finetune.training = original_joint_trainer()
        clip_finetune.run(args.datasets, args.methods, args.profile, args.device, args.check_updates)
    if args.command == "gaussian":
        from reproduction.gaussian import run
        if args.steps <= 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive steps and distinct seeds")
        run(args.seeds, args.device, args.steps)
    if args.command == "vision":
        from reproduction.vision import run
        if args.max_steps <= 0 or len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
            parser.error("Use positive steps, distinct methods and distinct seeds")
        run(args.dataset, args.shots, args.seeds, args.methods, args.profile, args.device, args.max_steps)
    if args.command == "features":
        from reproduction.features import prepare_features
        prepare_features(args.dataset, args.device, args.batch_size, args.kind)
    if args.command == "prepare":
        from reproduction.assets import prepare
        for asset in args.assets:
            prepare(asset)
    if args.command == "multibench":
        from reproduction.multibench import run
        from reproduction.multibench_resume import prepare
        if args.epochs <= 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive epochs and distinct seeds")
        arguments = (args.dataset, args.profile, args.seeds, args.device, args.epochs, args.warm_modality, args.source_sha256)
        prepare(*arguments)
        run(*arguments)


if __name__ == "__main__":
    main()
