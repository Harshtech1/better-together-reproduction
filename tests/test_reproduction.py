import importlib.util
import json
import pickle
import random
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from reproduction.common import MULTI, environment, file_hash, fingerprint, save_tensor
from reproduction.multibench import load_data
from reproduction.vision import Probe, class_means, sampled_indices
from reproduction.features import verify_splits
from reproduction.mimic import load_clinical
from reproduction.audio import split_fold
from reproduction.neurons import pearson
from reproduction.projection import initialize_projection
from reproduction.aligned import decision_axes, reference as clip_reference
from reproduction.audit import curriculum, predictions as replay_predictions, validation_grid
from reproduction.coverage import PUBLIC_VISION, PROBE_METHODS, project_counts
from reproduction.report import VISION_ORDER, capacity_controls, leave_one_seed_out, multibench_grid, public_clip_table, table2
from reproduction.paper_checks import paper_jobs, ready_reports, verified_reports
from reproduction.batch_ratio import cycle
from reproduction.vision import make_probe
from reproduction.geometry import margin
from reproduction.ratio import plane
from engine.models.head import UML
from finetune import train, validate


class ProtocolTests(unittest.TestCase):
    def test_imagenet_feature_matching_requires_bijection(self):
        from reproduction.imagenet_embeddings import match_images
        source = torch.eye(3)
        indices,cosines = match_images(source,source[[1,2,0]])
        self.assertEqual(indices.tolist(),[2,0,1])
        torch.testing.assert_close(cosines,torch.ones(3))
        with self.assertRaises(ValueError):
            match_images(source,source[[0,0,2]])

    def test_imagenet_replacements_reserve_exact_paths_and_partitions(self):
        from reproduction.esc_three_modal import select_paths, support_pool
        values = set(["other1","other2","matched"])
        result = select_paths(["absent","matched","missing"],values,random.Random(1))
        self.assertEqual(result[1],"matched")
        self.assertEqual(set(result),values)
        with self.assertRaises(ValueError):
            select_paths(["a","b"],{"b"},random.Random(1))
        data = dict(support_paths=["a","a"],support_partitions=["train","val"],
                    support_labels=torch.tensor([0,0]),support=torch.ones(2,3),test_path=["z"])
        with self.assertRaises(ValueError):
            support_pool(data)
        data["support_partitions"]=["train","train"]
        groups,pooled = support_pool(data)
        self.assertEqual(groups["train",0],{"a"})
        self.assertEqual(len(pooled),1)

    def test_esc_three_modality_uses_balanced_auxiliary_pool_and_init(self):
        from reproduction.esc_three_modal import auxiliary
        text = torch.eye(2)
        other = torch.tensor([[.8,.6],[.6,.8]]),torch.arange(2)
        (x,y),w = auxiliary("image_audio_text",other,text,2)
        self.assertEqual(y.tolist(),[0,1,0,1])
        torch.testing.assert_close(w,torch.nn.functional.normalize(other[0]+text))
        torch.testing.assert_close(x[2:],text)
        self.assertEqual(auxiliary("image_only",other,text,2),(None,None))

    def test_sketch_sensitivity_discards_conflicting_bytes_and_keeps_one_copy_per_label(self):
        from reproduction import esc_initialization_audit
        from reproduction.report import write_csv
        paths = ["a", "b", "c", "d", "e"]
        labels = np.array([0, 0, 1, 2, 2])
        rows = [dict(path=name, sha256=digest) for name, digest in zip(paths, ("A", "A", "B", "B", "C"))]
        with tempfile.TemporaryDirectory() as tmp, patch.object(esc_initialization_audit.heldout, "SKETCH", Path(tmp)):
            write_csv(Path(tmp) / "images.csv", rows, ["path", "sha256"])
            chosen, counts = esc_initialization_audit.unique_sketch(paths, labels)
        self.assertEqual(chosen.tolist(), [0, 4])
        self.assertEqual(counts, dict(unique_payloads=3, duplicate_groups=2, cross_class_groups=1, included=2))

    def test_esc_initialization_effect_weights_each_class_once(self):
        from reproduction.esc_initialization_audit import paired
        labels = np.concatenate((np.zeros(100, dtype=int), np.arange(1, 27)))
        before = np.zeros((2, len(labels)), dtype=bool)
        after = before.copy()
        after[0, labels == 0] = True
        measured = paired(before, after, labels)
        self.assertAlmostEqual(measured["gain_pp"], 50 / 27)
        self.assertAlmostEqual(measured["alternative_pct"], 50 / 27)
        self.assertEqual(measured["baseline_pct"], 0.)

    def test_imagenet_vit_reader_keeps_classes_that_cross_shards(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from reproduction.imagenet_vit_inputs import ordered_names, parquet_classes
        self.assertEqual(ordered_names(["n_1.JPEG","n_10.JPEG","n_2.JPEG"]), ["n_10.JPEG","n_1.JPEG","n_2.JPEG"])
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("one.parquet","two.parquet")]
            for path, labels, values in zip(paths, ([0, 0], [0, 1]), ([1, 2], [3, 4]), strict=True):
                pq.write_table(pa.table(dict(label=labels,clip_features=[[v]*512 for v in values])), path, row_group_size=1)
            groups = list(parquet_classes(paths))
            self.assertEqual([g[0] for g in groups], [0, 1])
            self.assertEqual(groups[0][1][:,0].tolist(), [1, 2, 3])
            self.assertEqual(groups[1][1][:,0].tolist(), [4])
            with self.assertRaisesRegex(ValueError, "noncontiguous"):
                list(parquet_classes(paths[::-1]))

    def test_table29_pairs_each_seed_on_the_same_test_images(self):
        from reproduction import text_tuning_report as summary
        from reproduction.common import save_json
        from reproduction.report import write_csv
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {}
            for seed in (1,2,3):
                for method in ("frozen","unfrozen","unimodal"):
                    dest = root/"text-tuning/stanford_cars"/method/f"seed-{seed}"
                    cfg = dict(roster=str(seed),lr=.001,wd=0,batch_size=64,max_steps=12800,
                               alpha=1,text_shots=15,pretrained_sha256="original",frozen_feature_sha256="features",environment={})
                    predicted = [0,1,0] if method=="unfrozen" else [0,0,0]
                    rows = [dict(split="test",image=str(i),label=y,prediction=p)
                            for i,(y,p) in enumerate(zip((0,1,1),predicted))]
                    write_csv(dest/"predictions.csv",rows,list(rows[0]))
                    info = dict(config=cfg,test_correct=sum(r["label"]==r["prediction"] for r in rows))
                    save_json(dest/"summary.json",info)
                    runs["stanford_cars",method,seed] = info,dest
            with patch("reproduction.common.OUT",root), patch.object(summary,"completed",return_value=runs):
                summary.compare_completed("stanford_cars")
                result = json.loads((root/"text-tuning/stanford_cars/paired.json").read_text())
                self.assertAlmostEqual(result["comparisons"]["unfrozen_vs_frozen"]["gain_pp"],100/3)
                self.assertEqual(result["test_items"],3)
                runs["stanford_cars","frozen",2][0]["config"]["roster"]="different"
                with self.assertRaisesRegex(ValueError,"matched settings"):
                    summary.compare_completed("stanford_cars")

    def test_full_tuning_uses_the_yaml_endpoints_and_preserves_existing_compatible_fits(self):
        import yaml
        from reproduction import full_finetune
        from reproduction.clip_finetune import settings
        from reproduction.common import VISION, save_json
        released = yaml.safe_load((VISION/"configs/finetune.yaml").read_text())
        expected = [(alpha,str(shot)) for alpha in released["alpha"] for shot in released["text_shot"]]
        self.assertEqual(settings("uml","paper"),expected)
        with tempfile.TemporaryDirectory() as tmp, patch.object(full_finetune,"OUT",Path(tmp)):
            config = dict(method="uml",alpha=1.0,implementation="new")
            old = dict(config,implementation=full_finetune.ORIGINAL_GRID_RUNNER)
            self.assertEqual(full_finetune.candidate_directory(config)[0],config)
            folder = Path(tmp)/"full_finetune"/fingerprint(old)
            save_json(folder/"validation.json",dict(config=old))
            self.assertEqual(full_finetune.candidate_directory(config)[0],config)
            save_tensor(folder/"model.pt",{"weights":torch.ones(1)})
            self.assertEqual(full_finetune.candidate_directory(config),(old,folder))
            self.assertEqual(full_finetune.candidate_directory(dict(config,alpha=.2))[0]["implementation"],"new")

    def test_exact_input_sensitivity_excludes_exposed_conflicted_and_repeated_test_items(self):
        from reproduction.appendix_inputs import retained_test
        inputs = [("train","a",0),("val","b",0),("test","a",1),("test","b",0),
                  ("test","c",0),("test","c",1),("test","d",1),("test","d",1),("test","e",0)]
        records = [dict(split=p,index=i,visual_sha256=k,label=y) for i,(p,k,y) in enumerate(inputs)]
        self.assertEqual(retained_test(records),[6,8])
        self.assertEqual([r["test_sensitivity"] for r in records[2:]],
                         ["seen_in_train_or_val","seen_in_train_or_val","conflicting_labels","conflicting_labels",
                          "retained","repeat_in_test","retained"])

    def test_table1_raw_blend_uses_probabilities_for_binary_and_multiclass_probes(self):
        from sklearn.linear_model import LogisticRegression
        from reproduction.table1_readout import probabilities
        rng = np.random.default_rng(11)
        x = rng.normal(size=(36,5))
        for classes in (2,3):
            labels = np.arange(len(x)) % classes
            probe = LogisticRegression().fit(x,labels)
            measured = probabilities(x,probe.coef_,probe.intercept_)
            np.testing.assert_allclose(measured,probe.predict_proba(x),rtol=1e-12,atol=1e-12)
            self.assertGreater(np.ptp(measured.max(axis=1)),.05)

    def test_table29_decoder_hooks_match_joint_adamw_after_reuse_checkpointing_and_resume(self):
        from copy import deepcopy
        from torch.utils.checkpoint import checkpoint
        from reproduction.text_tuning import DecoderAdamW
        torch.manual_seed(11)
        model = nn.Sequential(nn.Linear(5,8),nn.GELU(),nn.Linear(8,5))
        ref = deepcopy(model)
        opt = torch.optim.AdamW(ref.parameters(), lr=.002, weight_decay=0., foreach=False)
        hooks = DecoderAdamW(model,.002)
        for step,lr in enumerate((.002,.0006,.003,.0001)):
            if step==2:
                state = deepcopy(hooks.state_dict())
                hooks.close()
                model = deepcopy(model)
                hooks = DecoderAdamW(model,lr)
                hooks.load_state_dict(state)
            features = torch.randn(3,5)
            opt.zero_grad(set_to_none=True)
            hooks.lr = opt.param_groups[0]["lr"] = lr
            # Two caption uses of each parameter, including an activation-checkpointed branch.
            for network in (ref,model):
                loss = network(features).square().sum() + checkpoint(network, features*.3, use_reentrant=False).square().mean()
                loss.backward()
            opt.step()
            for p,q in zip(model.parameters(),ref.parameters(),strict=True):
                torch.testing.assert_close(p,q,rtol=0.,atol=0.)
                self.assertIsNone(p.grad)
        hooks.close()

    def test_table29_resumes_the_image_and_decoder_optimizers_and_replays_the_winner(self):
        from reproduction import text_tuning as tt
        from torch.utils.data import DataLoader
        class ImageEncoder(nn.Linear):
            def set_grad_checkpointing(self, enable=True):
                pass
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_model = ImageEncoder(2,3)
                self.head = nn.Linear(3,2,bias=False)
            def forward(self,img,txt=None):
                return self.head(self.vision_model(img)), None if txt is None else self.head(txt)
        def decoder(device, state):
            layer = nn.Embedding(4,3).to(device)
            if state:
                layer.load_state_dict(state)
            return layer,None
        def loader(data, *args, **kwargs):
            return DataLoader(data,*args,**dict(kwargs,num_workers=0))
        images = [dict(img=torch.tensor([i/8,1-i/8]),label=i%2) for i in range(8)]
        data = {p:images for p in ("train","val","test")}
        roster = dict(caption_ids=[0,1,2,3],caption_labels=[0,1,0,1],
                      image={p:[(str(i),i%2) for i in range(8)] for p in data})
        config = dict(dataset="fixture",method="unfrozen",seed=1,batch_size=4,max_steps=101,lr=.005)
        args = (config,data,roster,list(range(4)),None,torch.device("cpu"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(tt,"model_for",side_effect=lambda *_: Model()), \
                patch.object(tt,"resident_decoder",side_effect=decoder), patch.object(tt,"DataLoader",side_effect=loader), \
                patch.object(tt,"pooled",side_effect=lambda layer,_,ids:layer(torch.tensor(ids))):
            trial, retry = Path(tmp)/"trial", Path(tmp)/"retry"
            first = tt.fit(*args,trial)
            def interrupt(path,state):
                save_tensor(path,state)
                if path.name=="progress.pt":
                    raise InterruptedError
            with self.assertRaises(InterruptedError), patch.object(tt,"save_tensor",side_effect=interrupt):
                tt.fit(*args,retry)
            second = tt.fit(*args,retry)
            self.assertEqual(first["history_sha256"],second["history_sha256"])
            self.assertEqual(first["selected_step"],second["selected_step"])
            for artifact in ("model.pt","final-text.pt"):
                wanted, got = [torch.load(d / artifact,weights_only=True) for d in (trial,retry)]
                for name,value in wanted.items():
                    torch.testing.assert_close(value,got[name],rtol=0.,atol=0.)
            from reproduction.common import save_json
            save_json(retry / "roster.json",roster)
            tt.verify_selected(config,second,data,roster,torch.device("cpu"),retry)
            result = json.loads((retry / "summary.json").read_text())
            self.assertEqual((result["n_val"],result["n_test"]),(8,8))

    def test_appendix_caption_axes_retain_each_published_upper_endpoint(self):
        from collections import Counter
        from reproduction.ratio_appendix import REFERENCE
        from reproduction.ratio_figures import read_csv
        from reproduction.ratio_reference import APPENDIX
        records = read_csv(REFERENCE)
        self.assertEqual(len(records),1320)
        self.assertEqual(Counter(maximum for _,maximum,_ in APPENDIX.values()),{15:8,16:8})
        for fig,(ds,maximum,_) in APPENDIX.items():
            points = [r for r in records if int(r["figure"])==fig]
            coords = {(int(r["images_per_class"]),int(r["captions_per_class"])) for r in points}
            self.assertEqual(coords,{(n,m) for n in range(1,6) for m in range(maximum+1)})
            self.assertTrue(all(r["dataset"]==ds and 0<=int(r["highest_band"])-int(r["lowest_band"])<=1 for r in points))
        self.assertEqual(APPENDIX[27][:2],("dtd",16))
        self.assertEqual(APPENDIX[24][:2],("sun397",16))

    def test_budget_slope_contrasts_include_zero_captions_only_in_the_full_fit(self):
        from reproduction.ratio_figures import slopes
        grid = {(n,m):30+2*n-.5*m+(8 if m else 0) for n in range(1,6) for m in range(17)}
        positive = slopes(grid,15.,1)
        self.assertEqual(positive["image_slope"],2.)
        self.assertEqual(positive["caption_slope"],-.5)
        self.assertIsNone(positive["words_per_image"])
        original = plane([dict(images_per_class=n,captions_per_class=m,test_pct=acc) for (n,m),acc in grid.items()],15.)
        full = slopes(grid,15.,0)
        self.assertAlmostEqual(full["caption_slope"],original["points_per_caption"])
        del grid[4,16]
        with self.assertRaises(ValueError):
            slopes(grid,15.,0)

    def test_neuron_bars_and_axes_match_the_independent_trajectory_endpoints(self):
        from reproduction.neuron_figures import PROTOCOL, REFERENCE, read_reference
        units = json.loads(PROTOCOL.read_text())["paper_units"]
        curves, vertices, bars, baseline, err = read_reference(REFERENCE,units)
        self.assertEqual(len(bars),21)
        self.assertTrue(np.isnan(curves[0,2,0]))
        self.assertEqual(np.isnan(curves).sum(),1)
        self.assertEqual(vertices.sum(),890)
        self.assertAlmostEqual(baseline,.22,places=3)
        self.assertLess(err,.0005)
        self.assertTrue((curves[-1,0,7:] < 0).all())

    def test_neuron_replay_matches_scalar_pearson_and_within_label_shuffle(self):
        from reproduction.neuron_figures import shuffle_test, within_label_orders
        from reproduction.neuron_replay import correlations
        rng = np.random.default_rng(49)
        labels = np.repeat([0,1],8)
        x = rng.normal(size=(16,3))
        x[:,2] = 1.
        y = np.column_stack((-x[:,0], 4*x[:,1]+labels, np.zeros(16)))
        paired = torch.from_numpy(np.stack((x,y),axis=1))
        r = correlations([paired],labels).numpy()[0]
        for k,mask in enumerate((np.ones(16,dtype=bool),labels==1,labels==0)):
            self.assertAlmostEqual(r[k,1],np.corrcoef(x[mask,1],y[mask,1])[0,1],places=12)
            self.assertAlmostEqual(r[k,0],-1.,places=12)
            self.assertEqual(r[k,2],0.)
        orders = list(within_label_orders(labels,8,32))
        self.assertTrue(all(np.array_equal(labels,labels[o]) and len(set(o))==16 for o in orders))
        result, null = shuffle_test(paired.numpy(),labels,{"fixed":[0,2],"ranked":[1,0]},dict(draws=40,rng_seed=32))
        self.assertEqual(null.shape,(40,2))
        self.assertAlmostEqual(result[0]["observed"],.5,places=12)
        self.assertEqual(result[0]["p"],1/41)

    def test_pictured_supports_are_distinct_and_only_one_oxford_photo_differs(self):
        import csv
        from reproduction.decision_pairs import REFERENCE
        with REFERENCE.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["jpeg_sha256"] for r in rows}),15)
        for ds, count in (("oxford_pets",3),("dtd",4),("oxford_flowers",4)):
            train = [r for r in rows if r["dataset"]==ds and r["paper_role"]=="train"]
            test, = [r for r in rows if r["dataset"]==ds and r["paper_role"]=="test"]
            self.assertEqual(sum(int(r["seed_1_support"]) for r in train),count)
            self.assertEqual(len(train),4)
            self.assertEqual(test["paper_uml"],test["classname"])
            self.assertNotEqual(test["paper_image_only"],test["classname"])

    def test_prototype_encoder_bootstrap_keeps_both_encoders_together(self):
        from reproduction.clip_prototype_report import contrast
        from reproduction.coverage import CLIP_ENCODERS
        cells = {}
        for i, ds in enumerate(PUBLIC_VISION):
            for j, enc in enumerate(CLIP_ENCODERS):
                arm = {"uml_init":50.,"uml_init_prototype":50.+(i if j==0 else 2-i)}
                cells[ds,enc] = (arm,None,None)
        r = contrast(cells,"uml_init",CLIP_ENCODERS)
        self.assertEqual((r["delta_pp"],r["lower_95_pp"],r["upper_95_pp"]),(1.,1.,1.))

    def test_independent_aligned_readout_preserves_prototype_with_constant_logits(self):
        from reproduction.clip_prototype_audit import class_scores
        support = np.array([[1.,0.],[0.,1.],[-1.,0.]])
        query = support[[2,0]]
        s = class_scores(query,support,{"uml_init":(np.ones((3,2)),100.)})
        self.assertEqual(s["prototype"].argmax(axis=1).tolist(),[2,0])
        self.assertEqual(s["uml_init_prototype"].argmax(axis=1).tolist(),[2,0])
        self.assertTrue(np.isfinite(s["uml_init_prototype"]).all())

    def test_full_tuning_pdf_reference_agrees_with_existing_small_model_and_queue(self):
        import csv
        from reproduction.backbone_tuning_report import REFERENCE
        from reproduction.queue import commands
        from reproduction.report import FULL_TARGETS
        with REFERENCE.open(newline="") as f:
            table = {(int(r["table"]),r["method"]):r for r in csv.DictReader(f)}
        self.assertEqual(len(table),12)
        for j,method in enumerate(PROBE_METHODS):
            self.assertEqual([float(table[8,method][ds]) for ds in VISION_ORDER],FULL_TARGETS[j])
        commands_by_name = dict(commands("backbone-tuning"))
        self.assertEqual(len(commands_by_name),162)
        self.assertIn("dino_b8-oxford_pets-uml-paper",commands_by_name)

    def test_figure6_vector_bars_recover_printed_relative_changes(self):
        import csv
        from reproduction.audio_figure_audit import REFERENCE
        from reproduction.audio_unaligned import PAPER_GAINS
        from reproduction.queue import commands
        with REFERENCE.open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),6)
        for r in rows:
            n,s=int(r["subset"]),int(r["shots"])
            self.assertEqual(float(r["text_gain_relative_pct"]),PAPER_GAINS[n][s])
            for condition in ("image","text"):
                gain = 100*(float(r["audio_"+condition+"_pct"])/float(r["audio_only_pct"])-1)
                self.assertEqual(round(gain,1),float(r[condition+"_gain_relative_pct"]))
        self.assertEqual(len(list(commands("audio-unaligned-grid"))),12)

    def test_published_geometry_labels_use_the_relative_change_of_three_seed_means(self):
        import csv
        from reproduction.geometry_comparison import METRICS, REFERENCE, SHOTS, comparisons
        with REFERENCE.open(newline="") as stream:
            refs = list(csv.DictReader(stream))
        training = []
        for shot in SHOTS:
            for seed in (1,2,3):
                for method in PROBE_METHODS:
                    value = seed if method == "unimodal" else 3
                    metrics = {metric:value for group in METRICS.values() for metric in group}
                    training.extend([dict(shots=shot, method=method, seed=seed, split=part, **metrics) for part in ("train", "test")])
        compared = comparisons(training, refs)
        self.assertEqual(len(compared),52)
        self.assertTrue(all(r["relative_pct"] == 50. for r in compared))
        self.assertEqual({r["figure"] for r in compared if r["shots"]==1}, {44})
        self.assertTrue(all(r["paper_relative_pct"] < 0 for r in compared if r["figure"]==46))

    def test_table20_reference_and_caption_grid(self):
        from reproduction.clip_finetune import captions, settings
        from reproduction.clip_finetune_report import reference
        from reproduction.queue import commands
        table = reference()
        self.assertEqual(set(table), set(PUBLIC_VISION))
        self.assertEqual([round(np.mean([r[m] for r in table.values()]),2) for m in PROBE_METHODS], [56.42,60.02,74.71])
        self.assertEqual(len(settings("uml", "paper")),10)
        self.assertEqual(settings("unimodal", "paper"),[(0.,"none")])
        self.assertEqual(len(list(commands("clip-tuning"))),54)
        labels = torch.arange(3).repeat_interleave(20)
        x = torch.arange(120, dtype=torch.float32).reshape(60,2)
        data = {"x":x,"y":labels}
        before = torch.get_rng_state().clone()
        chosen, centers = captions(data,"15",2,3)
        same, _ = captions(data,"15",2,3)
        self.assertTrue(torch.equal(torch.get_rng_state(),before))
        self.assertTrue(torch.equal(chosen.tensors[0],same.tensors[0]))
        self.assertEqual(torch.bincount(chosen.tensors[1]).tolist(),[15]*3)
        self.assertTrue(torch.equal(class_means(*chosen.tensors,3),centers))
        mask = labels != 1
        incomplete, centers = captions({"x":x[mask],"y":labels[mask]},"average",2,3)
        self.assertEqual(incomplete.tensors[1].tolist(),[0,2])
        self.assertTrue(torch.equal(centers[1],torch.zeros_like(centers[1])))

    def test_figure47_row_rank_is_invariant_to_scale_and_tracks_ties(self):
        from reproduction.heatmap_alignment import ranking
        x = np.array([[3.,1.,2.],[1.,2.,2.],[4.,3.,0.]])
        r = ranking(x)
        self.assertEqual(r, ranking(2*x+7))
        self.assertEqual((r["strict_self_top"],r["self_top_including_ties"]),(1,2))
        self.assertAlmostEqual(r["mean_self_rank"],(1+1.5+3)/3)

    def test_finetune_joint_update_uses_one_step_and_the_weighted_stream_losses(self):
        from copy import deepcopy
        from torch.nn import functional as F
        from reproduction.finetune_ratio import joint_update
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = nn.Linear(2, 3)
                self.head = nn.Linear(3, 2, bias=False)
            def forward(self, img, txt):
                return self.head(self.visual(img)), self.head(txt)
        model = Net()
        wanted = deepcopy(model)
        images = {"img":torch.tensor([[.2,.4],[.5,.8]]),"label":torch.tensor([1,0])}
        texts = (torch.tensor([[.2,.5,1.],[1.,-.2,-.1]]),torch.tensor([0,1]))
        opt = torch.optim.SGD(model.parameters(),lr=.03)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt,gamma=.5)
        expected = torch.optim.SGD(wanted.parameters(),lr=.03)
        img, txt = wanted(images["img"],texts[0])
        loss = F.cross_entropy(img,images["label"]) + .2 * F.cross_entropy(txt,texts[1])
        loss.backward()
        expected.step()
        value = joint_update(model,opt,sched,images,texts,.2,torch.device("cpu"))
        self.assertAlmostEqual(value,float(loss.detach()))
        self.assertEqual(sched.get_last_lr(),[.015])
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),wanted.parameters())))

    def test_esc_transfer_manual_readout_matches_frozen_vision_rule(self):
        from functools import partial
        from torch.nn.functional import linear, normalize
        from reproduction.audio_prototypes import ARMS, independent_predictions
        from reproduction.prototypes import fit_centroids, predict
        generator = torch.Generator().manual_seed(17)
        for shots in (1, 2, 4):
            labels = torch.arange(5).repeat(shots)
            support = normalize(torch.randn(len(labels), 12, generator=generator))
            query = normalize(torch.randn(520, 12, generator=generator))
            weights = {m: torch.randn(5, 12, generator=generator) for m in ("audio_only", "audio_text")}
            models = {m: partial(linear, weight=w) for m,w in weights.items()}
            center, centroids = fit_centroids({"x":support, "y":labels}, 5)
            expected = predict(query, center, centroids, models, "cpu")
            replay = independent_predictions(support, labels, query, weights)
            self.assertEqual(set(ARMS), set(replay))
            self.assertTrue(all(torch.equal(expected[m], replay[m]) for m in ARMS))

    def test_esc_transfer_keeps_each_clip_in_one_resampling_unit(self):
        from reproduction.audio_prototypes import ARMS, bootstrap_classes, class_results
        rows = []
        for label in (0, 1):
            for clip in range(40):
                original_fold = 1 + clip // 8
                for fold in set(range(1, 6)) - {original_fold}:
                    for seed in range(3):
                        scores = {m:label for m in ARMS}
                        if label == 1 and clip < 8:
                            scores["audio_text"] = 0
                        rows.append(dict(file=f"{label}/{clip}", file_fold=original_fold, train_fold=fold, seed=seed, label=label, **scores))
        result = class_results(rows, ["a", "b"])
        self.assertEqual([r["gain_pp"] for r in result], [0.,20.])
        self.assertEqual(bootstrap_classes([0.,20.]), [0.,20.])
        with self.assertRaises(ValueError):
            class_results(rows+[rows[0]], ["a", "b"])

    def test_table1_bootstrap_retains_all_seed_decisions_for_an_item(self):
        from reproduction.table1_pairs import paired_interval
        delta = np.asarray([[1, -1],[0, -1],[-1, 1]])
        lo, hi = paired_interval(delta)
        self.assertAlmostEqual(lo, -100 / 3)
        self.assertEqual(hi, 0)
        self.assertEqual(paired_interval(np.tile(delta, (2, 1))), [lo, hi])

    def test_figure39_training_states_and_saved_matrix_reconstruction(self):
        from reproduction.gaussian import training_states
        from reproduction.gaussian_curve import manual_reconstruction
        generator = torch.Generator().manual_seed(31)
        pools = [torch.randn(200, 50, generator=generator) for _ in range(2)]
        device = torch.device("cpu")
        observed = []
        for step, model in training_states(2, pools, 2, device):
            with torch.no_grad():
                scores = model(pools[0][:5], 0)
                self.assertTrue(torch.equal(manual_reconstruction(pools[0][:5], model.state_dict()), scores))
                observed.append((step, scores.clone()))
        self.assertEqual([s for s,_ in observed], [0,1,2])
        self.assertFalse(torch.equal(observed[0][1], observed[2][1]))
        _, alone = next(training_states(2, pools[:1], 2, device))
        self.assertTrue(torch.equal(alone(pools[0][:5], 0), observed[0][1]))

    def test_table28_batch_stream_restarts_at_any_saved_update(self):
        from reproduction.finetune_ratio import batches
        for size,width in ((11,4),(2,8)):
            all_batches = list(batches(size,width,93,0,11))
            self.assertEqual(len(all_batches),11)
            for start in range(12):
                self.assertEqual(list(batches(size,width,93,start,11)),all_batches[start:])
            self.assertTrue(all(len(set(row))==min(size,width) for row in all_batches))

    def test_joint_and_alternating_finetuning_recover_model_and_optimizer_trajectory(self):
        from reproduction import finetune_ratio as ft
        from torch.utils.data import DataLoader, TensorDataset
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_model = nn.Linear(2,3)
                self.head = nn.Linear(3,2,bias=False)
            def forward(self, images, text=None):
                image_logits = self.head(self.vision_model(images)) if images is not None else None
                return image_logits, self.head(text) if text is not None else None
        images = [dict(img=torch.tensor([i/10, 1-i/10]),label=i%2) for i in range(10)]
        captions = TensorDataset(torch.tensor([[1.,0.,0.],[0.,1.,0.]]),torch.arange(2))
        common = dict(seed=1,method="uml_init",lr=.0001,wd=0.,batch_size=2)
        val = DataLoader(images,batch_size=5)
        def loader(data, **kwargs):
            return DataLoader(data,**dict(kwargs,num_workers=0))
        with tempfile.TemporaryDirectory() as temp, patch.object(ft,"model_for",side_effect=lambda *_:Toy()), \
                patch.object(ft,"DataLoader",side_effect=loader):
            for extra in (dict(ratio=1.,max_steps=5),dict(training="joint",dataset="test",alpha=.5,max_steps=101)):
                config = dict(common,**extra)
                states = []
                def checkpoint(path, state):
                    save_tensor(path,state)
                    if path.name=="progress.pt" and state["completed"]==config["max_steps"]:
                        states.append({k:v.detach().clone() for k,v in state["model"].items()})
                        if "training" in extra:
                            self.assertEqual(state["counts"],{"image":101,"text":101})
                base = Path(temp)/str(extra["max_steps"])
                complete, retried = base/"complete", base/"retried"
                with patch.object(ft,"save_tensor",side_effect=checkpoint):
                    first = ft.fit(config,images,captions,val,torch.device("cpu"),complete)
                def interrupt(path,state):
                    checkpoint(path,state)
                    if path.name=="progress.pt":
                        raise InterruptedError()
                with patch.object(ft,"save_tensor",side_effect=interrupt), self.assertRaises(InterruptedError):
                    ft.fit(config,images,captions,val,torch.device("cpu"),retried)
                with patch.object(ft,"save_tensor",side_effect=checkpoint):
                    second = ft.fit(config,images,captions,val,torch.device("cpu"),retried)
                self.assertEqual(first["selected"],second["selected"])
                self.assertEqual(first["trajectory_sha256"],second["trajectory_sha256"])
                self.assertEqual(len(states),2)
                self.assertTrue(all(torch.equal(states[0][k],v) for k,v in states[1].items()))

    def test_prototype_holdout_has_disjoint_deterministic_image_assignments(self):
        from reproduction.prototype_holdout import image_assignment
        train = [(f"class{label}/image{i}", label) for label in range(3) for i in range(28)]
        excluded = {f"class{label}/image{i}" for label in range(3) for i in range(3)}
        query, support = image_assignment("set", train, excluded)
        other_q, other_s = image_assignment("set", list(reversed(train)), excluded)
        def paths(rows):
            return [r["path"] for r in rows]
        self.assertEqual(paths(query), paths(other_q))
        self.assertEqual(len(query), 15)
        reserved = set(excluded) | set(paths(query))
        self.assertTrue(excluded.isdisjoint(paths(query)))
        for seed in ("1", "2", "3"):
            self.assertEqual(paths(support[seed]), paths(other_s[seed]))
            self.assertEqual([r["label"] for r in support[seed]], [0, 1, 2])
            self.assertTrue(reserved.isdisjoint(paths(support[seed])))
            reserved.update(paths(support[seed]))
        for row in query + sum(support.values(), []):
            self.assertEqual(train[row["index"]], (row["path"], row["label"]))
        with self.assertRaises(ValueError):
            image_assignment("set", train + train[:1], excluded)

    def test_holdout_replay_matches_all_seven_readouts_with_unsorted_supports(self):
        from reproduction.holdout_audit import replay
        from reproduction.prototypes import fit_centroids, predict
        from reproduction.prototype_holdout import METHODS
        generator = torch.Generator().manual_seed(74)
        support = dict(x=torch.randn(4, 7, generator=generator), y=torch.tensor([2, 0, 3, 1]))
        query = torch.randn(519, 7, generator=generator)
        models = {m:make_probe(dict(seed=10, method=m, image_dim=7, text_dim=9, classes=4, learn_scale=False), "cpu")
                  for m in METHODS}
        expected = predict(query, *fit_centroids(support, 4), models, "cpu")
        actual = replay(support, query, {m:model.state_dict() for m, model in models.items()}, "cpu")
        self.assertEqual(set(actual), set(expected))
        self.assertEqual(len(actual), 7)
        self.assertTrue(all(torch.equal(actual[k], v) for k,v in expected.items()))
        with self.assertRaises(ValueError):
            replay(dict(support, y=torch.tensor([2, 0, 2, 1])), query, {}, "cpu")

    def test_figure32_image_and_openllama_series_agree_with_table_values(self):
        from reproduction.language_study import references
        from reproduction.report import reference
        points = references()
        self.assertEqual(len(points), 25)
        for shots in (1, 2, 4, 8, 16):
            for encoder, method in (("image_only", "unimodal"), ("openllama", "uml_init")):
                self.assertAlmostEqual(points[encoder, shots], reference("sun397", method, shots), delta=.02)
        self.assertEqual([points[m, 1] for m in ("bert", "roberta", "gpt2")], [40.84, 41.06, 41.81])

    def test_table25_reference_agrees_with_relative_gains_and_folds_use_file_ids(self):
        from reproduction.audio_audit import fold_members
        from reproduction.audio_table import PUBLISHED, SHOTS
        from reproduction.report import AUDIO_RELATIVE_GAIN
        for subset, arms in PUBLISHED.items():
            for i, shots in enumerate(SHOTS):
                relative = 100 * (arms["audio_text"][i]/arms["audio_only"][i]-1)
                self.assertAlmostEqual(relative, AUDIO_RELATIVE_GAIN[subset][shots], delta=.1)
        rows = [dict(fold=fold, category=label, filename=f"{fold}-{label}-{i}")
                for fold in (5, 2, 1, 3, 4) for label in ("dog", "horse", "bell") for i in range(8)]
        split = fold_members(rows, {32:"dog", 1:"horse"}, 2, 2)
        self.assertEqual(split["train"], ["2-horse-0", "2-horse-1", "2-dog-0", "2-dog-1"])
        self.assertEqual(split["validation"], ["2-horse-2", "2-horse-3", "2-dog-2", "2-dog-3"])
        self.assertEqual(len(set(split["test"])), 64)
        self.assertTrue(all("bell" not in name and not name.startswith("2-") for name in split["test"]))

    def test_patch_token_replay_uses_the_trained_image_encoder_and_probe(self):
        from reproduction.ssl_audit import classify
        from reproduction.ssl_vision import SequenceUML, image_embedding
        torch.manual_seed(17)
        model = SequenceUML(8,12,4).eval()
        tokens = torch.randn(35,4,8)
        probe = dict(weights=torch.randn(3,256,dtype=torch.float64),bias=torch.randn(3,dtype=torch.float64),
                     classes=torch.tensor([7,8,12]))
        x = torch.from_numpy(image_embedding(model,tokens,"cpu")).double()
        expected = probe["classes"][(x @ probe["weights"].T + probe["bias"]).argmax(1)]
        self.assertTrue(torch.equal(classify(model,probe,tokens.numpy(),"cpu"),expected))

    def test_appendix_probe_means_require_all_nine_public_datasets(self):
        import csv
        from reproduction.report import additional_probe_averages
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reports").mkdir()
            for i, ds in enumerate(PUBLIC_VISION):
                rows = [dict(method=m, seed=s, test_pct=40+i+(5 if m == "uml_init" else 0)) for m in PROBE_METHODS for s in (1,2,3)]
                path = root / "reports" / f"{ds}-8shot-pilot-12800-unimodal_uml_uml_init-1_2_3.json"
                path.write_text(json.dumps(dict(experiment=ds, shots=8, profile="pilot", records=rows)))
                if i == 7:
                    additional_probe_averages(root)
                    self.assertFalse((root / "appendix_frozen_macro.csv").is_file())
            additional_probe_averages(root)
            with (root / "appendix_frozen_macro.csv").open() as f:
                scores = {r["method"]: r for r in csv.DictReader(f)}
            self.assertEqual(float(scores["uml_init"]["local_gain_pp"]), 5)
            self.assertAlmostEqual(float(scores["unimodal"]["paper_pct"]), np.mean([54.56,63,45.05,64.78,74.19,68.06,88.68,99.27,94.35]))

    def test_incomplete_seed_group_cannot_win_the_multibench_search(self):
        import csv
        from types import SimpleNamespace
        from reproduction import multibench
        from reproduction.common import fingerprint
        source = file_hash(Path(multibench.__file__))
        with tempfile.TemporaryDirectory() as tmp, patch.object(multibench, "OUT", Path(tmp)), patch("reproduction.report.OUT", Path(tmp)):
            root = Path(tmp)
            class Split:
                labels = np.zeros(4, dtype=int)
                def __len__(self):
                    return len(self.labels)
            split = Split()
            def fit(c, _, device, dest):
                if (c["method"], c["lr"], c["zdim"], c["seed"]) == ("unimodal", .01, 300, 0):
                    raise ValueError("Input X contains NaN.")
                score = 99 if (c["lr"], c["zdim"]) == (.01, 300) else 80 if (c["lr"], c["zdim"]) == (.001, 300) else 30
                saved = dict(config=c, validation_pct=score, seconds=0)
                (dest/"validation.json").write_text(json.dumps(saved))
                torch.save({}, dest/"model.pt")
                return saved
            probe = SimpleNamespace(predict=lambda x: split.labels)
            with patch.object(multibench, "load_data", return_value=([split]*3, "data")), \
                 patch.object(multibench, "fit_candidate", side_effect=fit), \
                 patch.object(multibench, "build_model", return_value=nn.Identity()), \
                 patch.object(multibench, "fit_probe", return_value=probe), \
                 patch.object(multibench, "embed_x", return_value=np.zeros((4, 10))):
                run = multibench.run("mosi", "paper", [0,1,2], "cpu", source_sha256=source)
            self.assertEqual(len(run["nonfinite_candidates"]), 1)
            self.assertTrue(all(r["config"]["lr"] == .001 for r in run["records"] if r["method"] == "unimodal"))
            self.assertTrue(all(r["config"]["lr"] == .01 for r in run["records"] if r["method"] == "uml"))
            tested = {p.parent.name for p in (root/"multibench/candidates").glob("*/test.json")}
            self.assertEqual(tested, {fingerprint(r["config"]) for r in run["records"]})
            report_path = root/"reports"/"mosi-paper-x-100-0_1_2.json"
            multibench_grid(run, report_path)
            with report_path.with_name(report_path.stem+"-validation-grid.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            rejected, = [r for r in rows if r["nonfinite_seeds"]]
            self.assertEqual((len(rows), rejected["nonfinite_seeds"], rejected["mean_validation_pct"]), (60, "0", ""))
            with report_path.with_name(report_path.stem+"-validation-seed-sensitivity.csv").open() as stream:
                folds = {int(r["omitted_seed"]): r for r in csv.DictReader(stream) if r["method"] == "unimodal"}
            self.assertEqual(float(folds[0]["lr"]), .01)
            self.assertEqual(folds[0]["omitted_seed_validation_pct"], "")
            self.assertEqual(float(folds[1]["lr"]), .001)

    def test_nonfinite_multibench_fit_is_recorded_once_and_other_failures_propagate(self):
        from reproduction.multibench import candidate_outcome
        from unittest.mock import Mock
        cfg = dict(dataset="mosi", method="unimodal", seed=0, zdim=300, lr=.01)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fit = Mock(side_effect=ValueError("Input X contains NaN.\nProbe error"))
            result = candidate_outcome(fit, cfg, (), "cpu", folder)
            self.assertEqual(result["status"], "nonfinite")
            self.assertNotIn("validation_pct", result)
            self.assertEqual(candidate_outcome(fit, cfg, (), "cpu", folder), result)
            self.assertEqual(fit.call_count, 1)
            fit = Mock(side_effect=ValueError("Only one class in training data"))
            with self.assertRaisesRegex(ValueError, "Only one class"):
                candidate_outcome(fit, cfg, (), "cpu", folder/"other")

    def test_alternate_backbone_references_keep_the_public_dataset_columns(self):
        from reproduction.backbones import published
        self.assertEqual(published("dinov2_b14", "oxford_pets")[1, "uml_init"], (18, 81.08))
        self.assertEqual(published("dinov2_l14", "stanford_cars")[-1, "unimodal"], (14, 88.16))
        self.assertEqual(published("dino_b8", "caltech101")[1, "uml_init"], (15, 80.23))
        for backbone in ("dinov2_b14", "dino_b8", "dino_b16", "dinov2_l14"):
            for ds in PUBLIC_VISION:
                self.assertEqual(len(published(backbone, ds)), 18)

    def test_prototype_readout_depends_only_on_support_and_the_individual_query(self):
        from reproduction.prototypes import fit_centroids, predict
        support = dict(x=torch.tensor([[0., 1.], [1., 0.], [0., 3.], [3., 0.]]), y=torch.tensor([0, 1, 0, 1]))
        center, centroids = fit_centroids(support, 2)
        self.assertTrue(torch.equal(center, torch.tensor([1., 1.])))
        query = torch.tensor([[1., 3.], [3., 1.]])
        models = {"uml_init": nn.Identity()}
        preds = predict(query, center, centroids, models, "cpu")
        self.assertEqual(preds["prototype"].tolist(), [0, 1])
        self.assertEqual(preds["uml_init"].tolist(), [1, 0])
        for name, values in predict(query.flip(0), center, centroids, models, "cpu").items():
            self.assertTrue(torch.equal(values.flip(0), preds[name]))
        for name, values in predict(query[:1], center, centroids, models, "cpu").items():
            self.assertTrue(torch.equal(values, preds[name][:1]))
        with self.assertRaises(ValueError):
            fit_centroids(support, 3)

    def test_observed_frame_pooling_is_invariant_to_extra_batch_padding(self):
        from reproduction.pooling import pool
        encoded = torch.tensor([[[1.], [3.], [20.]], [[2.], [4.], [9.]]])
        lengths = torch.tensor([2, 3])
        released, observed = pool(encoded, lengths)
        self.assertEqual(released[:, 0].tolist(), [8., 5.])
        self.assertEqual(observed[:, 0].tolist(), [2., 5.])
        extended = torch.cat([encoded, torch.ones(2, 2, 1) * 30], dim=1)
        self.assertTrue(torch.equal(observed, pool(extended, lengths)[1]))

    def test_pooling_selection_uses_paired_validation_counts_and_keeps_first_tie(self):
        from reproduction.pooling import selections
        rows, original = [], {}
        for method in ("unimodal", "uml"):
            for width, counts in ((10, [2, 4, 3]), (40, [1, 8, 0]), (150, [1, 0, 5])):
                for seed, count in enumerate(counts):
                    rows.append(dict(method=method, seed=seed, lr=.001, zdim=width, warm_epochs=0,
                                     observed_correct=count, candidate=f"{width}-{seed}"))
                    original[method, seed] = {"config": {"seed": seed, "zdim": 150}}
        chosen = selections(rows, original)
        self.assertEqual(len(chosen), 18)
        self.assertTrue(all(r["candidate"] == f"10-{r['seed']}" for r in chosen if r["arm"] == "observed_reselected"))
        with self.assertRaises(ValueError):
            selections(rows[:-1], original)

    def test_matched_control_uses_the_same_three_seeds_for_every_dataset(self):
        groups = defaultdict(dict)
        with tempfile.TemporaryDirectory() as tmp, patch("reproduction.report.OUT", Path(tmp)):
            for ds in VISION_ORDER:
                for method, value in (("unimodal", 20), ("capacity_control", 45), ("uml", 47), ("uml_init", 50)):
                    groups["1-shot","pilot",ds,method] = {s: value+s for s in (1,2,3)}
            self.assertIn("| pilot | 9/9 | 22.00% | 47.00% | 49.00% | 52.00% | +5.00 | 9/9 |", capacity_controls(groups))
            del groups["1-shot","pilot","dtd","capacity_control"][2]
            self.assertIn("| pilot | 8/9 | — | — | — | — | — | — |", capacity_controls(groups))

    def test_curriculum_fits_change_only_the_warmup_modality_and_receive_no_test_split(self):
        from reproduction import multibench
        with tempfile.TemporaryDirectory() as tmp, patch("reproduction.audit.OUT", Path(tmp)):
            root = Path(tmp)
            records = []
            for seed in (0, 1, 2):
                config = dict(method="uml", seed=seed, warm_epochs=70, warm_modality="x", data_sha256="data",
                              implementation=file_hash(Path(multibench.__file__)), environment=environment(torch.device("cpu")))
                candidate = root/"multibench"/"candidates"/fingerprint(config)
                candidate.mkdir(parents=True)
                (candidate/"model.pt").touch()
                (candidate/"validation.json").write_text(json.dumps(dict(config=config, validation_pct=51+seed)))
                records.append(dict(seed=seed, method="uml", config=config, validation_pct=51+seed))
            (root/"reports").mkdir()
            (root/"reports"/"mustard-paper-x-100-0_1_2.json").write_text(json.dumps(dict(records=records)))

            def fit(config, splits, device, directory):
                self.assertIsNone(splits[2])
                self.assertEqual(config, {**records[config["seed"]]["config"], "warm_modality": "y"})
                return dict(config=config, validation_pct=50+config["seed"])

            with patch.object(multibench, "load_data", return_value=(("train", [1,2], "test"), "data")), \
                    patch.object(multibench, "fit_candidate", side_effect=fit):
                curriculum("cpu")
            summary = json.loads(next((root/"checks"/"mustard-curriculum").glob("*/summary.json")).read_text())
            self.assertEqual(summary["difference_pp"], -1)
            self.assertEqual(summary["validation_examples"], 2)

    def test_omitted_seed_cannot_choose_its_own_hyperparameters(self):
        rows = [dict(method=m, lr=lr, zdim=10, warm_epochs=0, warm_modality="none", selected=lr==.001,
                     seed_0_validation_pct=a, seed_1_validation_pct=b, seed_2_validation_pct=c)
                for m in ("unimodal","uml") for lr,a,b,c in ((.001,30,80,60),(.0001,99,70,70))]
        for score in (99, 0):
            rows[1]["seed_0_validation_pct"] = score
            result = leave_one_seed_out(rows, [0,1,2])
            omitted = next(r for r in result if r["method"] == "unimodal" and r["omitted_seed"] == 0)
            self.assertEqual((omitted["lr"], omitted["tied_configurations"]), (.0001, 2))
            self.assertEqual(omitted["omitted_seed_validation_pct"], score)
            self.assertEqual(omitted["selection_mean_validation_pct"], 70)

    def test_replay_evidence_is_bound_to_the_current_report_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = dict(paper_jobs())
            self.assertEqual(len(jobs), 31)
            name = next(name for name in jobs if name.startswith("dtd-1shot-"))
            reports = root/"reports"
            reports.mkdir()
            report = reports/name
            report.write_text("{}")
            key, = ready_reports(root)
            folder = root/"checks"/"table2"/"run"
            folder.mkdir(parents=True)
            (folder/"per-checkpoint.csv").touch()
            (folder/"validation-candidates.csv").touch()
            (folder/"summary.json").write_text(json.dumps(dict(profile="paper", success=True, matched=15, checkpoints=15,
                                                               verified_selections=15, report_sha256s={name:key[1]})))
            self.assertEqual(ready_reports(root).keys() & verified_reports(root), {key})
            report.write_text('{"changed":true}')
            self.assertFalse(ready_reports(root).keys() & verified_reports(root))

    def test_tied_vision_validation_scores_select_first_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = dict(dataset="dtd", shots=2, seed=1, method="unimodal", lr=0.001, wd=0.0,
                        batch_size=32, learn_scale=True, alpha=0.0, text_shots="none")
            configurations = [base, {**base, "lr": 0.0001}]
            for config in configurations:
                dest = root/fingerprint(config)
                dest.mkdir()
                (dest/"model.pt").touch()
                (dest/"validation.json").write_text(json.dumps(dict(config=config, validation_pct=85.0, selected_step=101)))
            row = dict(config=base, method="unimodal", seed=1, validation_pct=85.0, selected_step=101)
            report = dict(records=[row], experiment="dtd", shots=2, profile="paper")
            grid = [(c["lr"], 0.0, 32, True, 0.0, "none") for c in configurations]
            with patch("reproduction.audit.hyperparams", return_value=grid):
                evidence = validation_grid(report, root)
                self.assertEqual([r["selected"] for r in evidence], [True, False])
                row["config"] = configurations[1]
                with self.assertRaisesRegex(ValueError, "Validation winner"):
                    validation_grid(report, root)

    def test_clip_average_requires_the_same_nine_datasets_on_both_sides(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp, patch("reproduction.report.OUT", Path(tmp)):
            cells = {}
            for i, ds in enumerate((*PUBLIC_VISION, "imagenet")):
                cells["clip_rn50", 1, ds] = {m: dict(local_pct=i + j, paper_pct=2*i + 2*j)
                                               for j, m in enumerate(PROBE_METHODS)}
            public_clip_table(cells)
            with (Path(tmp)/"clip_public_macro.csv").open() as stream:
                row, = list(csv.DictReader(stream))
            self.assertEqual(float(row["local_unimodal_pct"]), 4.0)
            self.assertEqual(float(row["paper_gain_pp"]), 4.0)
            del cells["clip_rn50", 1, "dtd"]
            self.assertEqual(public_clip_table(cells), [])

    def test_full_data_clip_uses_the_nine_table_21_columns(self):
        from reproduction.aligned import run
        from reproduction.queue import commands
        for method, average in zip(PROBE_METHODS, (78.21, 78.30, 79.65)):
            values = [clip_reference("clip_rn50", ds, -1, method) for ds in PUBLIC_VISION]
            self.assertAlmostEqual(np.mean(values), average, delta=.01)
        self.assertEqual(clip_reference("clip_rn50", "oxford_pets", -1, "uml_init"), 90.90)
        cells = {("clip_rn50", -1, ds): {} for ds in PUBLIC_VISION}
        with tempfile.TemporaryDirectory() as tmp:
            counts = {name: done for name,done,_,_ in project_counts(Path(tmp), cells)}
        self.assertEqual(counts["Table 21 · full-data aligned CLIP pilots"], 9)
        self.assertEqual(counts["Tables 22–23 · aligned CLIP pilots"], 0)
        self.assertEqual(len(list(commands("clip-full"))), 9)
        with self.assertRaisesRegex(ValueError, "ResNet-50"):
            run(["dtd"], ["clip_vit_b16"], [-1], [1,2,3], "pilot", "cpu")

    def test_unrelated_text_control_uses_the_same_active_class_ids(self):
        from reproduction.unrelated import matched_captions
        scenes = dict(y=torch.tensor([0,1,2,0,1,2]), x=torch.arange(6).reshape(-1,1))
        cars = dict(y=torch.tensor([2,0,2]), x=torch.zeros(3,1))
        scene_names = {"0":"street", "1":"hill", "2":"river"}
        car_names = {"0":"truck", "2":"van"}
        control, mapping = matched_captions(scenes, cars, scene_names, car_names)
        self.assertEqual(control["x"].flatten().tolist(), [0,2,3,5])
        self.assertEqual(control["y"].tolist(), [0,2,0,2])
        self.assertEqual([r["class_id"] for r in mapping], [0,2])
        self.assertEqual(mapping[1]["scene"], "river")
        with self.assertRaisesRegex(ValueError, "corresponding SUN397"):
            matched_captions(scenes, dict(y=torch.tensor([3])), scene_names, car_names)

    def test_checkpoint_hash_tracks_atomic_replacement_at_an_existing_path(self):
        import hashlib
        from reproduction.common import atomic_write
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint"
            for data in (b"version one", b"version two"):
                atomic_write(path, lambda p: p.write_bytes(data))
                self.assertEqual(file_hash(path), hashlib.sha256(data).hexdigest())

    def test_prototype_monitor_requires_matching_grid_replay_and_audit(self):
        from reproduction.paper_checks import prototype_audit_current, prototype_progress
        from reproduction.prototypes import PROTOCOL, source_report
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = source_report(root, "dtd", 2, "paper")
            source.parent.mkdir()
            source.write_text("new grid")
            self.assertEqual(prototype_progress(root), ([], []))
            with patch("reproduction.paper_checks.verified_reports", return_value={(source.name, file_hash(source))}):
                self.assertEqual(prototype_progress(root), ([("dtd", 2)], []))
                folder = root / "prototypes/paper/dtd/2shot"
                folder.mkdir(parents=True)
                summary = folder / "summary.json"
                summary.write_text(json.dumps(dict(inputs=dict(source_report_sha256=file_hash(source), protocol_sha256=file_hash(PROTOCOL)))))
                (folder / "per-seed.csv").touch()
                (folder / "predictions.pt").touch()
                self.assertEqual(prototype_progress(root), ([], [("dtd", 2)]))
                self.assertFalse(prototype_audit_current(root, [("dtd", 2)]))
                audit = root / "checks/prototypes/paper"
                audit.mkdir(parents=True)
                (audit / "summary.json").write_text(json.dumps(dict(dataset_shot_cells=1)))
                (audit / "per-dataset-shot.csv").write_text("dataset,shots,summary_sha256\ndtd,2," + file_hash(summary) + "\n")
                self.assertTrue(prototype_audit_current(root, [("dtd", 2)]))
                summary.write_text(summary.read_text() + "\n")
                self.assertFalse(prototype_audit_current(root, [("dtd", 2)]))

    def test_coverage_requires_all_expected_seeds_and_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"reports").mkdir()
            path = root/"reports"/"dtd-2shot-pilot-12800-unimodal_uml_uml_init-1_2_3.json"
            rows = [dict(seed=s, method=m, n_test=100) for s in (1, 2, 3) for m in PROBE_METHODS]
            for records, expected in ((rows[:-1] + [rows[0]], 0), (rows, 1)):
                path.write_text(json.dumps(dict(records=records)))
                coverage = {name: done for name, done, _, _ in project_counts(root)}
                self.assertEqual(coverage["Table 2 · frozen image probes, fixed settings"], expected)

    def test_report_checks_the_validation_winner_for_each_method(self):
        with tempfile.TemporaryDirectory() as tmp, patch("reproduction.report.OUT", Path(tmp)):
            root = Path(tmp)
            selected, options = [], []
            for method in ("unimodal", "uml"):
                for lr in (.0001,.001,.01):
                    for width in (10,40,150,300):
                        for warm in ((0,30,50,70) if method=="uml" else (0,)):
                            c = dict(dataset="mustard", seed=0, epochs=100, method=method, lr=lr, zdim=width,
                                     warm_epochs=warm, warm_modality="x" if warm else "none", batch_size=128,
                                     environment={"device":"unit test"}, data_sha256="data", implementation="code")
                            folder = root/"multibench"/"candidates"/str(len(options))
                            folder.mkdir(parents=True)
                            (folder/"validation.json").write_text(json.dumps(dict(config=c, validation_pct=len(options))))
                            options.append(c)
                selected.append(dict(config=options[-1], method=method, seed=0))
            path = root/"reports"/"mustard-paper-x-100-0.json"
            multibench_grid(dict(records=selected), path)
            self.assertTrue(path.with_name(path.stem+"-validation-grid.csv").is_file())
            selected[0]["config"]=options[0]
            with self.assertRaises(ValueError):
                multibench_grid(dict(records=selected), path)

    def test_text_to_image_schedule_counts_optimizer_updates(self):
        for ratio in (.25,.5,1.,2.,4.):
            batches = cycle(ratio)
            self.assertEqual(batches[0],"image")
            self.assertEqual(batches.count("text")/batches.count("image"), ratio)

    def test_selected_checkpoint_replay_includes_projection_and_negative_scale(self):
        model = Probe(3, 2, 2, True, True)
        with torch.no_grad():
            model.img_scale.fill_(-2.)
        inputs = torch.rand((517,3))
        torch.testing.assert_close(replay_predictions(inputs, model.state_dict(), torch.device("cpu")),
                                   model(inputs).argmax(1))

    def test_macro_requires_all_three_seeds_on_each_of_nine_datasets(self):
        import csv
        rows = [dict(dataset=ds, regime="2-shot", shots=2, profile="pilot", method=method, seed=seed,
                     run=f"{ds}-2shot-pilot-12800-unimodal_uml_uml_init-1_2_3",
                     test_pct=40.0+i+seed+(3.0 if method=="uml_init" else 0.0))
                for i,ds in enumerate(VISION_ORDER) for method in ("unimodal","uml_init") for seed in (1,2,3)]
        with tempfile.TemporaryDirectory() as tmp, patch("reproduction.report.OUT", Path(tmp)):
            result = Path(tmp)/"table2_macro.csv"
            table2(rows[:-1])
            self.assertFalse(result.exists())
            table2(rows)
            with result.open() as stream:
                measured = next(csv.DictReader(stream))
            self.assertEqual(float(measured["local_image_pct"]), 46.)
            self.assertEqual(float(measured["local_gain_pp"]), 3.)
            self.assertEqual(int(measured["datasets_improved"]), 9)

    def test_aligned_probe_and_pair_plane_preserve_the_shared_decision(self):
        cfg = dict(seed=1, aligned_encoder="clip_rn50", image_dim=3, classes=2, logit=4.60517)
        model = make_probe(cfg, torch.device("cpu"))
        self.assertIsInstance(model.project, nn.Identity)
        self.assertFalse(model.txt_scale.requires_grad)
        data = torch.tensor([[2., 3., 1.], [-4., 5., 0.]])
        torch.testing.assert_close(model(data), model.text_logits(data))
        axes = decision_axes(model.head.weight.detach(), data)
        torch.testing.assert_close(axes.T @ axes, torch.eye(2), atol=1e-5, rtol=0)
        self.assertEqual((data @ axes[:,0] < 0).int().tolist(), model(data).argmax(1).tolist())
        self.assertEqual(clip_reference("clip_rn50", "oxford_pets", 2, "uml"), 60.64)
        self.assertEqual(clip_reference("clip_vit_b16", "oxford_pets", 2, "uml"), 66.78)

    def test_ridge_projection_uses_only_shared_training_classes(self):
        head = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(3))
        target = torch.eye(3)[[1,0,2]]
        initialize_projection(head, torch.eye(3), torch.arange(3), target, torch.tensor([0,1]))
        want = torch.tensor([[.5,.5,0.],[.5,.5,0.],[0.,0.,1.]])
        torch.testing.assert_close(head.weight, want)

    def test_margin_uses_highest_incorrect_logit_even_on_errors(self):
        x = torch.tensor([[3.,1.],[1.,3.]])
        m, undefined = margin(x, torch.tensor([0,0]), torch.eye(2))
        torch.testing.assert_close(m, torch.tensor([2.,-2.]) / np.sqrt(2))
        self.assertEqual(undefined, 0)

    def test_exchange_rate_converts_captions_to_words(self):
        points = [dict(images_per_class=n,captions_per_class=m,test_pct=40+4*n+m)
                  for n in range(1,6) for m in range(6)]
        fit = plane(points, 12)
        self.assertAlmostEqual(fit["words_per_image"], 48.)
        self.assertAlmostEqual(fit["r_squared"], 1.)

    def test_esc_folds_use_distinct_recordings_and_reference_order(self):
        folds = torch.arange(1, 6).repeat_interleave(16)
        categories = (["dog"] * 8 + ["cat"] * 8) * 5
        data = dict(x=torch.arange(80).reshape(80, 1), folds=folds, categories=categories,
                    files=[f"{i}.wav" for i in range(80)], text=torch.tensor([[1.], [2.]]), ids=[175, 285])
        (train, val, test), text, paths = split_fold(data, {285: "cat", 175: "dog"}, 2, 2)
        self.assertEqual(train[0].flatten().tolist(), [16, 17, 24, 25])
        self.assertEqual(val[0].flatten().tolist(), [18, 19, 26, 27])
        self.assertEqual(test[0].shape[0], 64)
        self.assertEqual(text.flatten().tolist(), [1., 2.])
        self.assertEqual(len(set(paths[0] + paths[1] + paths[2])), 72)

    def test_activation_correlations_include_undefined_units(self):
        x = torch.tensor([[0., 0., 3.], [2., 2., 3.], [4., 4., 3.]])
        y = torch.tensor([[1., 3., 1.], [2., 2., 2.], [3., 1., 3.]])
        torch.testing.assert_close(pearson(x, y), torch.tensor([1., -1., 0.], dtype=torch.float64))

    def test_published_indices_are_cross_checked(self):
        part = {"paths":["oxford_pets/images/a.jpg"], "y":torch.tensor([1])}
        entries = {"indices":[0], "data":[{"impath":"./data/oxford_pets/images/a.jpg","label":1}]}
        self.assertEqual(sampled_indices(part,entries).tolist(),[0])
        entries["data"][0]["label"]=9
        with self.assertRaises(ValueError):
            sampled_indices(part,entries)

    def test_visual_inference_and_trim(self):
        vectors = torch.tensor([[1.,0.]]*4+[[-1.,0.]]+[[0.,2.]]*2)
        labels = torch.tensor([0]*5+[1]*2)
        self.assertTrue(torch.allclose(class_means(vectors,labels,2,True),torch.eye(2)*torch.tensor([1.,2.])))
        self.assertTrue(torch.allclose(class_means(vectors,labels,2)[0],torch.tensor([.6,0.])))
        before=vectors.clone()
        head=Probe(2,3,2,True,True)
        self.assertEqual(head(vectors).shape,(7,2))
        self.assertTrue(torch.equal(before,vectors))

    def test_resume_writes_loadable_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"weights.pt"
            for value in (1,2):
                save_tensor(path,{"weight":torch.tensor(value)})
                self.assertEqual(torch.load(path,weights_only=True)["weight"].item(),value)
            self.assertEqual(list(path.parent.iterdir()),[path])

    def test_mimic_split_is_independent_and_train_normalized(self):
        idx=list(range(40))
        random.Random(10).shuffle(idx)
        s=np.arange(40*5,dtype=float).reshape(40,5)
        y=np.arange(40)%2
        with tempfile.TemporaryDirectory() as tmp:
            def write(s):
                path=Path(tmp)/"im.pk"
                with path.open("wb") as f:
                    pickle.dump(dict(adm_features_all=s, ep_tdata=np.repeat(s[:,None,:],3,axis=1),
                                     y_icd9=np.repeat(y[:,None],8,axis=1)),f)
                return load_clinical(path,torch.device("cpu"))
            a=write(s)
            s[idx[4:8]]+=100000
            b=write(s)
            self.assertEqual([len(v) for v in a],[32,4,4])
            self.assertTrue(torch.equal(a[0].features[0],b[0].features[0]))
            self.assertTrue(torch.equal(a[1].features[0],b[1].features[0]))
            self.assertFalse(torch.equal(a[2].features[0],b[2].features[0]))

    def test_validation_restores_freeze_and_training_mode(self):
        backbone=nn.Sequential(nn.Linear(3,3),nn.Dropout())
        backbone.num_features=3
        model=UML("",0,2,vision_backbone=backbone)
        model.train()
        model.vision_model.requires_grad_(False).eval()
        validate(model,[{"img":torch.zeros(2,3),"label":torch.tensor([0,1])}],device="cpu")
        self.assertTrue(model.training)
        self.assertFalse(model.vision_model.training)
        before=[p.clone() for p in backbone.parameters()]
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
        raw=[{"img":torch.ones(2,3),"label":torch.tensor([0,1])}]
        train(model,raw,None,raw,None,opt,sched,device="cpu",max_iters=2,eval_freq=1)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,backbone.parameters())))


if __name__=="__main__":
    unittest.main()
