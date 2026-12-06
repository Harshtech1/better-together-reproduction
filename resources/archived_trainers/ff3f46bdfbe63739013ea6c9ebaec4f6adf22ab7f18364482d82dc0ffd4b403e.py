"""Reproduce the experiments on a single machine from the repository root."""
import argparse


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
    train = subs.add_parser("multibench", help="Table 1 target-only linear probes")
    train.add_argument("--dataset", choices=["mustard", "mosi", "mosei", "ur_funny", "mimic", "mimic_legacy"], default="mustard")
    train.add_argument("--profile", choices=["pilot", "paper","warmup"], default="pilot")
    train.add_argument("--warm-modality", choices=["x", "y","release-y"], default="x")
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    train.add_argument("--device", default="cuda")
    train.add_argument("--source-sha256", help="Resume a prior sweep using its locally archived MultiBench runner")
    gauss = subs.add_parser("gaussian", help="Appendix E.14 fixed-budget reconstruction")
    gauss.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    gauss.add_argument("--steps", type=int, default=500)
    gauss.add_argument("--device", default="cpu")
    neurons = subs.add_parser("neurons", help="Reconstruct the MUStARD activation-correlation analysis over 30 epochs")
    neurons.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    neurons.add_argument("--device", default="cuda")
    audio = subs.add_parser("audio", help="Appendix E.13.3 aligned audio and text on the five ESC folds")
    audio.add_argument("--subsets", type=int, nargs="+", choices=[19,27], default=[19,27])
    audio.add_argument("--shots", type=int, nargs="+", choices=[1,2,4], default=[1,2,4])
    audio.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    audio.add_argument("--profile", choices=["pilot","paper"], default="pilot")
    audio.add_argument("--device", default="cuda")
    subs.add_parser("report", help="Write paper comparisons, per-seed CSVs and the pilot figure")
    subs.add_parser("provenance", help="Archive exact local sources and installed package versions")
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
    if args.command == "audio":
        from reproduction.audio import run
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Use distinct seeds")
        run(args.subsets, args.shots, args.seeds, args.profile, args.device)
    if args.command == "neurons":
        from reproduction.neurons import run
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Use distinct seeds")
        run(args.seeds, args.device)
    if args.command == "finetune":
        from reproduction.full_finetune import run
        if args.max_steps <= 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive steps and distinct seeds")
        run(args.dataset,args.seeds,args.methods,args.profile,args.device,args.max_steps)
    if args.command == "provenance":
        from reproduction.provenance import record
        record()
    if args.command == "vision-suite":
        from reproduction.suite import run_suite
        run_suite(args.datasets,args.shots,args.seeds,args.profile,args.device,args.prepare,args.resume)
    if args.command == "report":
        from reproduction.report import report
        report()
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
        if args.source_sha256:
            from reproduction.replay import archived_multibench
            run = archived_multibench(args.source_sha256).run
        else:
            from reproduction.multibench import run
        if args.epochs <= 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive epochs and distinct seeds")
        run(args.dataset, args.profile, args.seeds, args.device, args.epochs, args.warm_modality)


if __name__ == "__main__":
    main()
