"""Reconstruct the frozen and trainable text encoder ablation in v1 Table 29."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .assets import MODELS, model_path
from .common import OUT, VISION, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .features import benchmark, load_features, names_and_labels, text_examples, verify_splits
from .finetune_ratio import batches, predictions
from .full_finetune import model_for
from .report import write_csv
from engine.datasets.utils import DatasetWrapper, TextTensorDataset
from engine.optimizer.optim import build_optimizer
from engine.optimizer.scheduler import build_lr_scheduler
from engine.tools.utils import set_random_seed
from engine.transforms.default import build_transform


PROTOCOL = Path(__file__).with_name("text_tuning_protocol.json")
DATASETS = ("stanford_cars", "sun397")
METHODS = ("unimodal", "frozen", "unfrozen")


def resident_decoder(device, resume=None):
    from transformers import LlamaConfig, LlamaModel, LlamaTokenizer
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    path = model_path("text")
    config = LlamaConfig.from_pretrained(str(path), local_files_only=True)
    config.use_cache = False
    with torch.device("meta"):
        model = LlamaModel(config).float()
    rotary = LlamaRotaryEmbedding(config, device="cpu")
    if resume is None:
        original = torch.load(path / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
        # This HF release moved identical per-layer RoPE buffers to a shared nonpersistent module.
        legacy = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(len(model.layers))}
        if set(original) != {"model."+k for k in model.state_dict()} | legacy | {"lm_head.weight"}:
            raise ValueError("Unexpected entries in the pinned OpenLLaMA checkpoint")
        for name in legacy:
            torch.testing.assert_close(original[name].float(), rotary.inv_freq, rtol=.001, atol=1e-8)
        weights = {k:original["model."+k] for k in model.state_dict()}
    else:
        weights = resume
    model.load_state_dict({k:v.to(device=device, dtype=torch.float32) for k,v in weights.items()}, strict=True, assign=True)
    # HF creates RoPE frequencies as a nonpersistent buffer, absent from state_dict.
    model.rotary_emb = rotary.to(device)
    if any(p.device.type == "meta" for p in (*model.parameters(), *model.buffers())):
        raise ValueError("Unmaterialized OpenLLaMA tensors")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokenizer = LlamaTokenizer.from_pretrained(str(path), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def pooled(decoder, tokenizer, captions):
    batch = tokenizer(captions, padding=True, truncation=True, max_length=decoder.config.max_position_embeddings,
                      return_tensors="pt").to(decoder.embed_tokens.weight.device)
    hidden = decoder(**batch, use_cache=False).last_hidden_state
    mask = batch.attention_mask.unsqueeze(-1)
    return (hidden * mask).sum(1) / mask.sum(1)


class DecoderAdamW:
    """Update each decoder leaf once its complete gradient is ready, retaining AdamW moments between steps."""

    def __init__(self, model, lr, *, check_first_step=False):
        self.lr = lr
        self.optimizers = {name:torch.optim.AdamW([param], lr=lr, weight_decay=0.0, foreach=False)
                           for name,param in model.named_parameters()}
        self.check_first_step = check_first_step
        self.trace = {}
        self.handles = [param.register_post_accumulate_grad_hook(self.hook(name)) for name,param in model.named_parameters()]

    def hook(self, name):
        def step(param):
            optimizer = self.optimizers[name]
            optimizer.param_groups[0]["lr"] = self.lr
            if self.check_first_step:
                if name in self.trace:
                    raise ValueError(f"The single-update diagnostic visited {name} twice")
                grad = param.grad.detach().reshape(-1)
                index = int(grad.abs().argmax())
                value, derivative = float(param.detach().reshape(-1)[index]), float(grad[index])
                norm = float(torch.linalg.vector_norm(grad))
            optimizer.step()
            if self.check_first_step:
                after = float(param.detach().reshape(-1)[index])
                expected = value - self.lr * derivative / (abs(derivative) + optimizer.param_groups[0]["eps"])
                self.trace[name] = dict(parameter=name, elements=param.numel(), index=index, gradient=derivative,
                                        gradient_norm=norm, before=value, after=after, expected=expected, error=abs(after-expected))
                optimizer.state.clear()
            param.grad = None
        return step

    def state_dict(self):
        return {name: opt.state_dict() for name,opt in self.optimizers.items()}

    def load_state_dict(self, states):
        if states.keys() != self.optimizers.keys():
            raise ValueError("Saved decoder optimizer tensors differ from the trainable model")
        for name, opt in self.optimizers.items():
            opt.load_state_dict(states[name])

    def close(self):
        for handle in self.handles:
            handle.remove()


def inputs(dataset, seed):
    bench = benchmark(dataset)
    verify_splits(bench)
    captions, caption_labels, missing = text_examples(bench, dataset)
    text, meta = load_features(dataset, "text")
    labels = torch.tensor(caption_labels)
    if (not torch.equal(labels, text["y"]) or text["missing_classes"] != missing or
            meta["config"]["data"] != file_hash(VISION / "descriptions/cupl" / f"descriptors_{dataset}.json")
            or tuple(meta["config"]["model"]) != MODELS["text"]):
        raise ValueError(f"CuPL inputs and frozen OpenLLaMA features disagree for {dataset}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6000 + seed)
        ids = torch.arange(len(captions))
        selected = TextTensorDataset(ids, labels, ids, n_shots=15).input_tensor
    rosters = {p:names_and_labels(getattr(bench,p)) for p in ("train","val","test")}
    data = {p:DatasetWrapper(getattr(bench,p), build_transform("crop")) for p in rosters}
    roster = dict(image=rosters, caption_ids=selected.tolist(), caption_labels=labels[selected].tolist(),
                  caption_missing_classes=missing)
    return data, roster, captions, text["x"], meta["sha256"], bench.num_classes


def joint_step(image_model, image_opt, schedule, batched, text_features, text_labels, text_opt):
    image_model.train()
    image_opt.zero_grad(set_to_none=True)
    device = image_model.head.weight.device
    image_logits, text_logits = image_model(batched["img"].to(device), text_features)
    image_loss = F.cross_entropy(image_logits, batched["label"].to(device))
    losses = [image_loss]
    if text_logits is not None:
        losses.append(F.cross_entropy(text_logits, text_labels.to(device)))
    if text_opt is not None:
        text_opt.lr = image_opt.param_groups[0]["lr"]
    loss = sum(losses)
    if not bool(torch.isfinite(loss.detach())):
        raise ValueError("Nonfinite joint training loss")
    loss.backward()
    image_opt.step()
    schedule.step()
    return [float(x.detach()) for x in losses]


def make_config(dataset, method, seed, assets_sha, classes, roster, text_sha, device):
    return dict(dataset=dataset, method=method, seed=seed, classes=classes, text_dim=0 if method=="unimodal" else 3200,
                lr=5e-5, wd=0.0, batch_size=64, max_steps=12800, alpha=0.0 if method=="unimodal" else 1.0,
                text_shots=0 if method=="unimodal" else 15, protocol_sha256=file_hash(PROTOCOL),
                roster=fingerprint(roster), image_model=list(MODELS["image"]), text_model=list(MODELS["text"]),
                pretrained_sha256=assets_sha, frozen_feature_sha256=text_sha, environment=environment(device),
                implementation_sha256=file_hash(Path(__file__)))


def check_update(dataset, device):
    import math
    from torch.utils.data import default_collate

    seed = 1
    data, roster, captions, cached, text_sha, classes = inputs(dataset, seed)
    dest = OUT / "checks/text-tuning" / dataset
    with run_lock(dest):
        image_indices = next(batches(len(data["train"]),4,1000+2*seed,0,1))
        sample = default_collate([data["train"][j] for j in image_indices])
        cap_indices = next(batches(len(roster["caption_ids"]),4,1001+2*seed,0,1))
        ids = [roster["caption_ids"][j] for j in cap_indices]
        labels = torch.tensor([roster["caption_labels"][j] for j in cap_indices])
        texts = [captions[i] for i in ids]
        set_random_seed(seed)
        image_model = model_for(dict(classes=classes, text_dim=3200), device)
        image_opt = build_optimizer(image_model.parameters(), "adamw", 5e-5, 0.0)
        scheduler = build_lr_scheduler(image_opt, "cosine", 50, 12800, "linear", 1e-5)
        initial_lr = image_opt.param_groups[0]["lr"]
        decoder, tokenizer = resident_decoder(device)
        status(f"Table 29 {dataset}, loaded {len(decoder.layers)} decoder layers for the joint update")
        decoder.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        live = pooled(decoder, tokenizer, texts)
        frozen = cached[ids].to(device)
        with torch.no_grad():
            before = live.detach().clone()
            max_difference = float((before-frozen).abs().max())
            min_cos = float(F.cosine_similarity(before,frozen).min())
            live_logits = image_model(None, before)[1]
            cache_logits = image_model(None, frozen)[1]
            logits_error = float((live_logits-cache_logits).abs().max())
            torch.testing.assert_close(live_logits, cache_logits, rtol=3e-4, atol=2e-4)
            if min_cos < .99999:
                raise ValueError("Resident OpenLLaMA does not reproduce the frozen embeddings")
        watched = {"vision_backbone":image_model.vision_model.patch_embed.proj.weight,
                   "image_projection":image_model.img_proj.weight, "shared_head":image_model.head.weight}
        initial = {k:v.detach().clone() for k,v in watched.items()}
        text_opt = DecoderAdamW(decoder, initial_lr, check_first_step=True)
        losses = joint_step(image_model,image_opt,scheduler,sample,live,labels,text_opt)
        text_opt.close()
        decoder.eval()
        with torch.inference_mode():
            after = pooled(decoder, tokenizer, texts)
            movement = {k:float((v-initial[k]).abs().max()) for k,v in watched.items()}
            embedding_change = float((after-before).abs().mean())
        trace = [text_opt.trace[n] for n,_ in decoder.named_parameters()]
        if (len(trace) != len(list(decoder.parameters())) or
                any(not math.isfinite(r["gradient_norm"]) or r["gradient_norm"] <= 0 or
                    r["after"] == r["before"] or r["error"] > 2e-7 for r in trace)
                or any(not math.isfinite(v) or v <= 0 for v in (*movement.values(), embedding_change))):
            raise ValueError("A text tensor, image backbone, projection, or shared head failed its AdamW update check")
        write_csv(dest / "decoder-update.csv", trace, list(trace[0]))
        save_json(dest / "summary.json", dict(dataset=dataset, seed=seed, profile="one real joint training update",
                  image_items=[roster["image"]["train"][i] for i in image_indices], text_ids=ids,
                  texts=texts, text_labels=labels.tolist(), cached_text_sha256=text_sha, protocol_sha256=file_hash(PROTOCOL),
                  decoder_source_sha256=file_hash(model_path("text") / "pytorch_model.bin"),
                  image_source_sha256=file_hash(model_path("image") / "model.safetensors"),
                  tokenizer_sha256=file_hash(model_path("text") / "tokenizer.model"),
                  implementation_sha256=file_hash(Path(__file__)), runtime=environment(device),
                  real_updates=1, learning_rate=initial_lr, image_loss=losses[0], text_loss=losses[1],
                  decoder_layers=len(decoder.layers), trainable_text_parameters=sum(r["elements"] for r in trace),
                  updated_text_tensors=len(trace), max_first_adamw_error=max(r["error"] for r in trace),
                  frozen_live_feature_max_abs=max_difference, frozen_live_feature_min_cosine=min_cos,
                  frozen_live_logit_max_abs=logits_error, mean_feature_change=embedding_change, image_updates=movement,
                  peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=="cuda" else None,
                  trace_sha256=file_hash(dest / "decoder-update.csv")))
        status(f"Table 29 {dataset}, verified {len(trace)} first-step AdamW updates and all three image-side components")


def fit(config, data, roster, captions, cached, device, dest):
    seed, method = config["seed"], config["method"]
    path = dest / "progress.pt"
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu") if path.is_file() else {}
    if state and state["config"] != config:
        raise ValueError(f"Different resumable Table 29 settings in {dest}")
    set_random_seed(seed)
    image_model = model_for(config, device)
    image_model.vision_model.set_grad_checkpointing(enable=True)
    image_opt = build_optimizer(image_model.parameters(), "adamw", config["lr"], 0.0)
    scheduler = build_lr_scheduler(image_opt, "cosine", 50, config["max_steps"], "linear", 1e-5)
    decoder, tokenizer, text_opt = None, None, None
    if method == "unfrozen":
        decoder, tokenizer = resident_decoder(device, state.get("decoder"))
        decoder.train()
        text_opt = DecoderAdamW(decoder, image_opt.param_groups[0]["lr"])
    start = state.get("step", 0)
    history = state.get("history", [])
    best_state = state.get("best_image")
    stale, best_count, best_step = state.get("stale", 0), state.get("best_count", -1), state.get("best_step", 0)
    if state:
        image_model.load_state_dict(state["image"])
        image_opt.load_state_dict(state["image_opt"])
        scheduler.load_state_dict(state["schedule"])
        scheduler.successor.load_state_dict(state["cosine"])
        if text_opt is not None:
            text_opt.load_state_dict(state["decoder_opt"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    del state
    batch_size, steps = config["batch_size"], config["max_steps"]
    image_seed = 1000+2*seed
    image_sampler = batches(len(data["train"]), batch_size, image_seed, start, steps)
    loader = DataLoader(data["train"], batch_sampler=image_sampler, num_workers=2,
                        generator=torch.Generator().manual_seed(image_seed))
    image_stream = iter(loader)
    text_stream = batches(len(roster["caption_ids"]), batch_size, image_seed+1, start, steps)
    ids, text_labels = torch.tensor(roster["caption_ids"]), torch.tensor(roster["caption_labels"])
    val_loader = DataLoader(data["val"], batch_size, shuffle=False, num_workers=2)
    last = start
    for index in range(start, steps):
        if stale >= 10:
            break
        features, labels = None, None
        if method != "unimodal":
            samples = next(text_stream)
            selected = ids[samples]
            labels = text_labels[samples]
            features = (pooled(decoder, tokenizer, [captions[i] for i in selected.tolist()])
                        if decoder is not None else cached[selected].to(device))
        lr = image_opt.param_groups[0]["lr"]
        losses = joint_step(image_model, image_opt, scheduler, next(image_stream), features, labels, text_opt)
        del features
        last = index+1
        if index % 100 == 0:
            pred, truth = predictions(image_model, val_loader, device)
            correct = int((pred == truth).sum())
            history.append(dict(step=last, learning_rate=lr, image_loss=losses[0], text_loss=losses[1] if len(losses)>1 else None,
                                validation_correct=correct, validation_items=len(truth), validation_pct=100*correct/len(truth)))
            if correct > best_count:
                best_count, best_step, stale = correct, last, 0
                best_state = {k:v.detach().cpu().clone() for k,v in image_model.state_dict().items()}
            else:
                stale += 1
            write_csv(dest / "validation.csv", history, list(history[0]))
            status(f"Table 29 {config['dataset']} {method} seed {seed}, update {last}, validation {correct}/{len(truth)}")
        # An atomic checkpoint holds both towers, the independent shuffles' offset and the winner, including after an interruption.
        if index % 100 == 0 and stale < 10 and last < steps:
            save_tensor(path, dict(config=config, step=last, image=image_model.state_dict(), image_opt=image_opt.state_dict(),
                                    schedule={k:v for k,v in scheduler.state_dict().items() if k!="successor"},
                                    cosine=scheduler.successor.state_dict(), best_image=best_state,
                                    decoder=decoder.state_dict() if decoder is not None else None,
                                    decoder_opt=text_opt.state_dict() if text_opt is not None else None,
                                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                                    history=history, stale=stale, best_count=best_count, best_step=best_step))
    if last < steps and stale < 10:
        raise RuntimeError("Table 29 training did not reach a stopping condition")
    if text_opt is not None:
        text_opt.close()
        save_tensor(dest / "final-text.pt", decoder.state_dict())
    del decoder, text_opt, image_opt, scheduler
    image_model.load_state_dict(best_state)
    save_tensor(dest / "model.pt", best_state)
    fit_info = dict(config=config, selected_step=best_step, completed_steps=last,
                    best_val_correct=best_count, stopped_for_patience=stale>=10,
                    selected_image_sha256=file_hash(dest / "model.pt"), history_sha256=file_hash(dest / "validation.csv"))
    if method == "unfrozen":
        fit_info["final_decoder_sha256"] = file_hash(dest / "final-text.pt")
    save_json(dest / "fit.json", fit_info)
    path.unlink(missing_ok=True)
    return fit_info


def verify_selected(config, fit_info, data, roster, device, dest):
    if (config != fit_info["config"] or fit_info["selected_image_sha256"] != file_hash(dest / "model.pt")
            or fit_info["history_sha256"] != file_hash(dest / "validation.csv")):
        raise ValueError(f"Table 29 selected fit evidence differs at {dest}")
    if config["method"] == "unfrozen" and file_hash(dest / "final-text.pt") != fit_info["final_decoder_sha256"]:
        raise ValueError(f"Table 29 final text checkpoint differs at {dest}")
    image_model = model_for(config, device)
    image_model.load_state_dict(torch.load(dest / "model.pt", weights_only=True, map_location="cpu"))
    records, counts = [], {}
    for part in ("val","test"):
        pred, truth = predictions(image_model, DataLoader(data[part], 64, shuffle=False, num_workers=2), device)
        names, labels = zip(*roster["image"][part])
        if truth.tolist() != list(labels):
            raise ValueError(f"Unexpected evaluation order in {dest} {part}")
        correct = int((pred == truth).sum())
        if part == "val" and correct != fit_info["best_val_correct"]:
            raise ValueError("Replayed Table 29 model differs from the validation winner")
        counts.update({part+"_correct": correct, "n_"+part: len(labels), part+"_pct":100*correct/len(labels)})
        records.extend(dict(split=part, image=n, label=y, prediction=z) for n,y,z in zip(names,labels,pred.tolist(),strict=True))
    write_csv(dest / "predictions.csv", records, list(records[0]))
    save_json(dest / "summary.json", dict(**fit_info, **counts, roster_sha256=file_hash(dest / "roster.json"),
              predictions_sha256=file_hash(dest / "predictions.csv"), fit_sha256=file_hash(dest / "fit.json")))


def run(dataset, methods, seeds, device):
    assets = dict(image=file_hash(model_path("image") / "model.safetensors"),
                  text=file_hash(model_path("text") / "pytorch_model.bin"),
                  tokenizer=file_hash(model_path("text") / "tokenizer.model"))
    for seed in seeds:
        data, roster, captions, cached, text_sha, classes = inputs(dataset, seed)
        for method in methods:
            config = make_config(dataset, method, seed, assets, classes, roster, text_sha, device)
            dest = OUT / "text-tuning" / dataset / method / f"seed-{seed}"
            with run_lock(dest):
                if (dest / "config.json").is_file() and json.loads((dest / "config.json").read_text()) != config:
                    raise ValueError(f"Table 29 run settings differ from {dest / 'config.json'}")
                save_json(dest / "config.json", config)
                save_json(dest / "roster.json", roster)
                fit_path = dest / "fit.json"
                fit_info = json.loads(fit_path.read_text()) if fit_path.is_file() else fit(config,data,roster,captions,cached,device,dest)
                verify_selected(config,fit_info,data,roster,device,dest)
                status(f"Table 29 {dataset} {method} seed {seed} selected checkpoint replayed on all validation and test images")
