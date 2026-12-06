"""Save exact epoch boundaries for the archived public-affect MultiBench training loop."""
import functools
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .assets import AFFECT_SHA
from .common import OUT, environment, file_hash, fingerprint, resolve_device, run_lock, save_json, save_tensor, status
from .pooling import grid
from .replay import archived_multibench, training_source


SOURCE = "e34348785b55e3a9ebf6b41d582f23f5e36a4e7abd57d2faa7752acb7ba2c426"


def train(model, dataset, config, device, directory, every=5, stop_at=None):
    """Use the released per-epoch permutations, warmup, paired updates and dropout RNG."""
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    gx = torch.Generator().manual_seed(2*config["seed"] + 1000)
    gy = torch.Generator().manual_seed(2*config["seed"] + 1001)
    state_path = directory / "training-state.pt"
    losses, resumed, elapsed = [], [], 0.
    if state_path.is_file():
        saved = torch.load(state_path, map_location="cpu", mmap=True, weights_only=True)
        if (saved.get("format_version") != 1 or saved["config"] != config or saved["completed_epochs"] != len(saved["losses"])
                or not 0 < saved["completed_epochs"] <= config["epochs"]):
            raise ValueError(f"MultiBench checkpoint does not match the requested experiment at {state_path}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        gx.set_state(saved["gx"])
        gy.set_state(saved["gy"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        random.setstate(saved["python_rng"])
        algorithm, keys, pos, has_gauss, cached = saved["numpy_rng"]
        np.random.set_state((algorithm, keys.numpy(), pos, has_gauss, cached))
        losses, resumed, elapsed = saved["losses"], saved["resumed"], saved["seconds"]
        resumed.append(dict(epoch=saved["completed_epochs"], checkpoint_sha256=file_hash(state_path),
                            saved_by_sha256=saved["implementation_sha256"]))
        del saved
    started = time.perf_counter()
    for epoch in range(len(losses), config["epochs"]):
        model.train()
        x_order = torch.randperm(len(dataset), generator=gx).split(config["batch_size"])
        y_order = torch.randperm(len(dataset), generator=gy).split(config["batch_size"])
        warm = epoch < config["warm_epochs"]
        for ix, iy in zip(x_order, y_order, strict=True):
            x = None if warm and config["warm_modality"] == "y" else dataset.batch(0, ix)
            y = None
            if config["method"] == "uml" and not (warm and config["warm_modality"] == "x"):
                y = dataset.batch(1, iy)
            terms = model(x, y)
            loss = terms["loss_x"] + terms["loss_y"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        # Store loss as a tensor so a genuine NaN can be retained for the original finite-score policy.
        losses.append(loss.detach().cpu())
        done = epoch + 1
        if done % every == 0 or done == config["epochs"] or done == stop_at:
            a, keys, pos, has, cached = np.random.get_state()
            save_tensor(state_path, dict(format_version=1, implementation_sha256=file_hash(Path(__file__)), config=config,
                        completed_epochs=done, model=model.state_dict(), optimizer=opt.state_dict(),
                        gx=gx.get_state(), gy=gy.get_state(), cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None, python_rng=random.getstate(),
                        numpy_rng=(a, torch.from_numpy(keys.copy()), pos, has, cached), losses=losses, resumed=resumed,
                        seconds=elapsed+time.perf_counter()-started))
        if done == 1 or done % 25 == 0:
            status(f"{config['dataset']} {config['method']} seed={config['seed']} epoch={done}/{config['epochs']} loss={loss.item():.5f}")
        if done == stop_at:
            return losses, resumed, elapsed+time.perf_counter()-started
    return losses, resumed, elapsed+time.perf_counter()-started


def candidate(runner, config, splits, device, directory):
    with run_lock(directory):
        metrics = directory / "validation.json"
        if metrics.is_file() and (directory / "model.pt").is_file():
            return json.loads(metrics.read_text())
        training, val, _ = splits
        runner.set_seed(config["seed"])
        model = runner.build_model(training, config, device)
        losses, resumes, seconds = train(model, training, config, device, directory)
        probe_started = time.perf_counter()
        state = directory / "training-state.pt"
        finite_losses = [v.item() if torch.isfinite(v).item() else None for v in losses]
        execution = directory / "execution.json"
        save_json(execution, dict(original_trainer_sha256=SOURCE, checkpoint_implementation_sha256=file_hash(Path(__file__)),
                  config_sha256=fingerprint(config), saved_every_epochs=5, restored=resumes, epochs=len(losses),
                  final_state_sha256=file_hash(state), epoch_end_losses=finite_losses))
        probe = runner.fit_probe(model, training, config["dataset"], config["batch_size"])
        accuracy = 100*probe.score(runner.embed_x(model, val, config["batch_size"]), val.labels)
        save_tensor(directory / "model.pt", {k:v.cpu() for k,v in model.state_dict().items()})
        result = dict(config=config, validation_pct=accuracy, seconds=seconds+time.perf_counter()-probe_started,
                      execution_sha256=file_hash(execution))
        save_json(metrics, result)
        state.unlink(missing_ok=True)
        return result


def prepare(dataset, profile, seed_ids, device_name, epochs, direction, requested_source):
    """Precompute supported archived candidates; the original runner still selects and scores the winners."""
    if (dataset not in ("mosi","mosei","ur_funny") or profile not in ("pilot","paper") or list(seed_ids) != [0,1,2]
            or epochs != 100 or direction != "x" or (requested_source or training_source(dataset, profile)) != SOURCE):
        return
    from .multibench import DATASETS, candidate_outcome
    device = resolve_device(device_name)
    base = dict(dataset=dataset, batch_size=DATASETS[dataset][2], epochs=epochs, data_sha256=AFFECT_SHA[dataset],
                implementation=SOURCE, environment=environment(device))
    runner, splits = None, None
    for config in grid(base):
        if profile == "pilot" and (config["lr"], config["zdim"], config["warm_epochs"]) != (.0001, 40, 0):
            continue
        folder = OUT / "multibench/candidates" / fingerprint(config)
        if ((folder / "model.pt").is_file() and (folder / "validation.json").is_file()) or (folder / "nonfinite.json").is_file():
            continue
        if runner is None:
            runner = archived_multibench(SOURCE)
            splits, data_hash = runner.load_data(dataset, device)
            if data_hash != base["data_sha256"]:
                raise ValueError(f"Unexpected checksum for the {dataset} release")
        candidate_outcome(functools.partial(candidate, runner), config, splits, device, folder)


def state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def audit(device_name):
    device = resolve_device(device_name)
    runner = archived_multibench(SOURCE)
    (original, original_val, original_test), data_sha = runner.load_data("mosi", device)

    class FirstRows:
        def __init__(self, split, count):
            self.split, self.count = split, count
            self.features = [x[:count] for x in split.features]
            self.labels = split.labels[:count]

        def __len__(self):
            return self.count

        def batch(self, modality, ix):
            return self.split.batch(modality, ix)

    training, val, test = FirstRows(original, 96), FirstRows(original_val, 64), FirstRows(original_test, 64)
    dest = OUT / "checks/multibench-resume" / device.type
    rows = []
    with run_lock(dest):
        for method in ("unimodal","uml"):
            config = dict(dataset="mosi", method=method, seed=1, epochs=3, batch_size=32, zdim=10, lr=.001,
                          warm_epochs=int(method=="uml"), warm_modality="x" if method=="uml" else "none", implementation=SOURCE)
            runner.set_seed(1)
            reference = runner.build_model(training, config, device)
            original_losses = torch.stack([v.cpu() for _,v in runner.train_epochs(reference, training, config)])
            original_state = state_digest(reference)
            original_test_features = runner.embed_x(reference, test, 32)
            original_probe = runner.fit_probe(reference, training, "mosi", 32)
            reference_pred = original_probe.predict(original_test_features)
            expected_val = 100*original_probe.score(runner.embed_x(reference, val, 32), val.labels)
            with tempfile.TemporaryDirectory(dir=dest) as scratch:
                runner.set_seed(1)
                partial = runner.build_model(training, config, device)
                train(partial, training, config, device, Path(scratch), every=1, stop_at=1)
                del partial
                runner.set_seed(1)
                resumed = runner.build_model(training, config, device)
                losses, restarts, _ = train(resumed, training, config, device, Path(scratch), every=1)
                replay_state = state_digest(resumed)
                x = runner.embed_x(resumed, test, 32)
                replay_pred = runner.fit_probe(resumed, training, "mosi", 32).predict(x)
                if (len(restarts) != 1 or restarts[0]["epoch"] != 1 or original_state != replay_state
                        or not torch.equal(original_losses, torch.stack(losses)) or not np.array_equal(x, original_test_features)
                        or not np.array_equal(replay_pred, reference_pred)):
                    raise ValueError("Restoring a saved MultiBench epoch changed the original archived trajectory")
                finished = candidate(runner, config, (training,val,test), device, Path(scratch))
                execution = json.loads((Path(scratch) / "execution.json").read_text())
                if (finished["validation_pct"] != expected_val or (Path(scratch) / "training-state.pt").exists() or
                        [r["epoch"] for r in execution["restored"]] != [1,3] or
                        candidate(runner, config, (training,val,test), device, Path(scratch)) != finished):
                    raise ValueError("The recovered MultiBench candidate did not publish a reusable original validation score")
            rows.append(dict(method=method, train_segments=len(training), test_segments=len(test), updates=9, restored_at_epoch=1,
                             parameters=sum(p.numel() for p in reference.parameters()), model_sha256=original_state,
                             test_features_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                             decisions_sha256=hashlib.sha256(np.asarray(replay_pred,dtype="<i8").tobytes()).hexdigest(),
                             validation_pct=expected_val, losses=original_losses.tolist()))
        save_json(dest / "summary.json", dict(dataset="mosi", original_trainer_sha256=SOURCE, data_sha256=data_sha,
                  runtime=environment(device), implementation_sha256=file_hash(Path(__file__)), results=rows))
    return rows
