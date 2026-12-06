"""Compare the ten printed MUStARD units with all three seeds and test within-label clip correspondence."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from .common import OUT, atomic_write, environment, file_hash, run_lock, save_json, status
from .neuron_replay import GROUPS, PARTS, correlations


REFERENCE = Path(__file__).with_name("neuron_figure_reference.csv")
PROTOCOL = Path(__file__).with_name("neuron_control_protocol.json")


def read_reference(path, units):
    curves = np.full((30, len(GROUPS), len(units)), np.nan)
    vertices = np.zeros(curves.shape, dtype=bool)
    bars = {}
    baseline = None
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        r, epoch = row["correlation"], row["epoch"]
        if epoch == "baseline":
            baseline = float(r)
            continue
        neuron, group = int(row["neuron"]), GROUPS.index(row["group"])
        if epoch == "endpoint":
            bars[neuron, group] = float(r)
        elif r:
            ix = int(epoch), group, units.index(neuron)
            curves[ix] = float(r)
            vertices[ix] = row["retained_vertex"] == "1"
    if (len(rows) != 922 or len(bars) != 21 or baseline is None or np.isfinite(curves).sum() != 899
            or vertices.sum() != 890 or np.any(abs(curves[np.isfinite(curves)]) > 1)):
        raise ValueError("The published neuron plots have incomplete axes or samples")
    bar_error = max(abs(r - curves[-1, group, units.index(unit)]) for (unit, group), r in bars.items())
    if bar_error > .0005:
        raise ValueError("The independently calibrated printed bars and curve endpoints disagree")
    return curves, vertices, bars, baseline, float(bar_error)


def within_label_orders(labels, draws, seed):
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        order = np.arange(len(labels))
        for g in groups:
            order[g] = rng.permutation(g)
        yield order


def standardized(x):
    centered = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    norms = np.linalg.norm(centered, axis=0)
    return np.divide(centered, norms, where=norms > 0, out=np.zeros_like(centered))


def shuffle_test(raw, labels, selections, protocol):
    units = sorted(set().union(*map(set, selections.values())))
    positions = {name: [units.index(u) for u in chosen] for name, chosen in selections.items()}
    a, b = (standardized(raw[:, i, :][:, units]) for i in (0, 1))
    def score(order):
        point = np.abs(np.einsum("ij,ij->j", a, b[order]))
        return [point[ix].mean() for ix in positions.values()]
    observed = score(np.arange(len(labels)))
    null = np.array([score(order) for order in within_label_orders(labels, protocol["draws"], protocol["rng_seed"])])
    summary = []
    for col, (name, used) in enumerate(selections.items()):
        null_values = null[:, col]
        lo, hi = np.quantile(null_values, [.025, .975])
        n = int(np.count_nonzero(null_values >= observed[col]))
        summary.append(dict(selection=name, units=" ".join(map(str, used)), observed=observed[col],
                            null_mean=null_values.mean(), null_lower=lo, null_upper=hi, exceedances=n,
                            draws=len(null_values), p=(1+n)/(1+len(null_values))))
    return summary, null


def write_rows(path, rows):
    if path.suffix == ".gz":
        from .audio_prototypes import write_predictions
        write_predictions(path, rows)
    else:
        from .report import write_csv
        write_csv(path, rows, list(rows[0]))


def plot(path, paper, local, units):
    os.environ.setdefault("MPLCONFIGDIR", str(OUT/"matplotlib"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    colors = ("#14765f", "#285eab", "#ad456a")
    fig = Figure(figsize=(14, 6.3))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 5, sharex=True, sharey=True)
    fig.subplots_adjust(left=.059,right=.991,top=.865,bottom=.18,wspace=.18,hspace=.33)
    for i, (ax, unit) in enumerate(zip(axes.flat, units, strict=True)):
        for group, color in enumerate(colors):
            ax.plot(paper[:, group, i], color=color, ls="--", lw=1.15)
            ax.plot(local[:, group, unit], color=color, lw=1.55)
        ax.set_title(f"Neuron {unit}", fontsize=11)
        ax.set_xticks([0, 10, 20, 29])
        ax.axhline(0, color="0.5", lw=.55)
        ax.grid(axis="y", alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(-1, 1)
    fig.suptitle("MUStARD cross-modal correlations on the ten published neurons", fontsize=15)
    fig.supxlabel("Published epoch index   ·   Local epoch 1 through 30", fontsize=10, y=.075)
    fig.supylabel("Pearson correlation", fontsize=11)
    legend = [Line2D([], [], color=c, label=s) for c, s in zip(colors, ("All clips", "Sarcastic", "Non-sarcastic"))]
    legend += [Line2D([], [], color="#222", ls=ls, label=s) for ls, s in (("--","Paper"), ("-","GB10 host, seed 0 test clips"))]
    fig.legend(handles=legend, loc="lower center",bbox_to_anchor=(.5,.008), ncols=5, frameon=False)
    atomic_write(path, lambda p: fig.savefig(p, format="png", dpi=150))


def compare(root=OUT):
    protocol = json.loads(PROTOCOL.read_text())
    units = protocol["paper_units"]
    paper, vertices, bars, baseline, bar_error = read_reference(REFERENCE, units)
    folder = root/"neuron-figures"
    curve_rows, alignments, endpoints, controls, draws, seed_metrics, source = [], [], [], [], [], [], []
    for seed in protocol["seeds"]:
        data = root/"neuron-replay"/f"seed-{seed}"
        inp = json.loads((data/"summary.json").read_text())
        if (inp["seed"] != seed or inp["archived_values"] != 27900 or inp["max_archived_error"] > 1e-8
                or file_hash(data/"activations.pt") != inp["activations_sha256"]
                or file_hash(data/"correlations.pt") != inp["correlations_sha256"]):
            raise ValueError(f"MUStARD raw evidence changed for seed {seed}")
        source.append(dict(seed=seed, summary=(data/"summary.json").relative_to(root).as_posix(),
                           sha256=file_hash(data/"summary.json"), max_archived_error=inp["max_archived_error"]))
        raw = torch.load(data/"activations.pt", weights_only=True, mmap=True)
        labels = {k:v.numpy() for k, v in raw["labels"].items()}
        curves = {k:v.numpy() for k,v in torch.load(data/"correlations.pt", weights_only=True).items()}
        # A correlation over all clips must center across the pooled observations.
        pooled = (torch.cat([raw["activations"][part][i] for part in PARTS]) for i in range(31))
        pooled_labels = np.concatenate([labels[part] for part in PARTS])
        # correlations traverses epochs once per label group.
        curves["pooled"] = correlations(list(pooled), pooled_labels).numpy()
        labels["pooled"] = pooled_labels
        chosen = dict(paper_ids=units, validation_ranked=np.argsort(-abs(curves["validation"][-1, 0]), kind="stable")[:10].tolist())
        group_results, null = shuffle_test(raw["activations"]["test"][-1].numpy(), labels["test"], chosen, protocol)
        for row in group_results:
            expected = np.mean(abs(curves["test"][-1, 0, chosen[row["selection"]]]))
            if abs(row["observed"] - expected) > 1e-12:
                raise ValueError("The held-out permutation statistic differs from its source correlation tensor")
            controls.append(dict(seed=seed, **row))
        draws.extend(dict(seed=seed, draw=i+1, paper_ids=row[0], validation_ranked=row[1]) for i,row in enumerate(null))
        for part, scores in curves.items():
            final = scores[-1][:, units]
            start = scores[0]
            ordered = np.argsort(-abs(scores[-1, 0]), kind="stable")[:10]
            seed_metrics.append(dict(seed=seed, split=part, clips=len(labels[part]), sarcastic=int((labels[part]==1).sum()),
                                     paper_unit_count=len(units), endpoint_mean_abs_r=np.mean(abs(final[0])),
                                     initial_mean_abs_r=np.mean(abs(start[0, units])),
                                     same_sign_as_paper=int(np.count_nonzero(np.sign(paper[-1, 0]) == np.sign(final[0]))),
                                     non_sarcastic_larger=int(np.count_nonzero(abs(final[2]) > abs(final[1]))),
                                     top10_overlap=len(set(units) & set(ordered)), top10_ids=" ".join(map(str,ordered)),
                                     paper_untrained_max=baseline, untrained_max=start[0].max(), untrained_max_abs=abs(start[0]).max()))
            for (unit, group), printed in bars.items():
                endpoints.append(dict(seed=seed, split=part, neuron=unit, group=GROUPS[group],
                                      paper_bar=printed, local_epoch30=scores[-1, group, unit]))
            for offset in protocol["paper_epoch_offsets"]:
                local = scores[offset:offset+30][:, :, units]
                errors = abs(local - paper)
                for figure, positions in ((11, [0]), (40, list(range(1, 10)))):
                    vals = errors[:, :, positions]
                    kept = vertices[:, :, positions]
                    alignments.append(dict(seed=seed, split=part, epoch_offset=offset, figure=figure,
                                           samples=int(np.isfinite(vals).sum()), retained=int(kept.sum()),
                                           mean_absolute_r_error=np.nanmean(vals), retained_only_mae=np.mean(vals[kept]),
                                           final_overall_mae=np.mean(vals[-1, 0])))
                for t, g, u in np.argwhere(np.isfinite(paper)):
                    curve_rows.append(dict(seed=seed, split=part, figure=11 if u==0 else 40, neuron=units[u],
                                           group=GROUPS[g], paper_epoch=t, local_epoch=t+offset, epoch_offset=offset,
                                           paper_r=paper[t, g, u], retained=int(vertices[t, g, u]), local_r=local[t, g, u]))
        if seed == protocol["seeds"][0]:
            plot(folder/"published-and-heldout.png", paper, curves["test"][1:], units)
    tables = {"per-epoch.csv.gz":curve_rows, "epoch-alignment.csv":alignments, "figure10-bars.csv":endpoints,
              "per-seed-split.csv":seed_metrics, "within-label-control.csv":controls, "shuffled-statistics.csv.gz":draws}
    for name, rows in tables.items():
        write_rows(folder/name, rows)
    result = dict(reference_sha256=file_hash(REFERENCE), protocol_sha256=file_hash(PROTOCOL), sources=source,
                  implementation_sha256=file_hash(Path(__file__)),
                  paper_units=units, measured_curve_samples=int(np.isfinite(paper).sum()), retained_vertices=int(vertices.sum()),
                  max_bar_endpoint_difference=bar_error, archived_values=27900*len(source), curve_pairs=len(curve_rows),
                  split_sizes={k:len(v) for k,v in labels.items()}, mean_abs_endpoint_paper=float(np.mean(abs(paper[-1, 0]))),
                  evidence_sha256={name:file_hash(folder/name) for name in (*tables, "published-and-heldout.png")})
    save_json(folder/"summary.json", result)
    status(f"Compared {len(curve_rows):,} local/published correlations and generated {len(draws):,} held-out shuffles")
    return result


def run():
    from .neuron_replay import run as replay
    from .neurons import run as baseline
    torch.set_num_threads(3)
    marker = OUT/"analyses/mustard-neurons/latest.json"
    archived = json.loads(marker.read_text()) if marker.is_file() else {}
    if archived.get("seeds") != [0,1,2] or archived.get("config", {}).get("environment") != environment(torch.device("cpu")):
        archived = baseline([0,1,2], "cpu")
    digest = archived["config"]["training_implementation"]
    if not (OUT/"provenance/sources"/(digest+".py")).is_file():
        from . import multibench
        from .provenance import record
        if digest != file_hash(Path(multibench.__file__)):
            raise ValueError(f"The MUStARD training source archived under {digest} is required to replay this run")
        record()
    replay()
    with run_lock(OUT/"neuron-figures"):
        return compare()
