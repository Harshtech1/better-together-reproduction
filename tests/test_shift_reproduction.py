import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from reproduction import affect_pairs, mustard_selection, queue, shift_dino, shift_evaluation, shift_reference, shift_support, vision


class ShiftReproductionTests(unittest.TestCase):
    def test_table21_resampling_keeps_decisions_on_the_same_image_together(self):
        from reproduction.clip_table21_pairs import image_draws

        x = np.array([[0,1,0,0],[1,0,1,1],[1,0,1,0]], dtype=bool)
        correct = np.stack([x, x[[1,2,0]], ~x])
        draws = image_draws(correct, np.random.default_rng(20), 200)
        np.testing.assert_array_equal(draws[:,0], draws[:,1])
        np.testing.assert_allclose(draws[:,0] + draws[:,2], 100.)
        self.assertGreater(draws[:,0].std(), 0.)

    def test_affect_arm_requires_the_entire_grid_and_all_three_finite_seeds_for_a_setting(self):
        from reproduction import affect_arm
        from reproduction.assets import AFFECT_SHA
        from reproduction.common import environment, fingerprint
        from reproduction.pooling import grid

        device = torch.device("cpu")
        base = dict(dataset="mosi", batch_size=32, epochs=100, data_sha256=AFFECT_SHA["mosi"], implementation="historical",
                    environment=environment(device))
        with tempfile.TemporaryDirectory() as temp, patch.object(affect_arm, "training_source", return_value="historical"):
            root = Path(temp)
            configs = [c for c in grid(base) if c["method"] == "unimodal"]
            for i, c in enumerate(configs):
                if i == len(configs)-1:
                    self.assertIsNone(affect_arm.validation(root, "mosi", "paper", "unimodal", device))
                folder = root / "multibench/candidates" / fingerprint(c)
                folder.mkdir(parents=True)
                if i == 1:
                    (folder / "nonfinite.json").write_text(json.dumps(dict(config=c, status="nonfinite")))
                else:
                    (folder / "validation.json").write_text(json.dumps(dict(config=c, validation_pct=99.0 if i < 3 else 60.0)))
                    (folder / "model.pt").touch()
            _, evidence, selected = affect_arm.validation(root, "mosi", "paper", "unimodal", device)
            self.assertEqual(len(evidence), 36)
            self.assertEqual([c for c, _, _ in selected], configs[3:6])

    def test_oxford_arm_waits_until_every_competing_rate_is_decided(self):
        from reproduction.ssl_identified_arm import identified

        rates, seeds = (.0001, .001, .01), (0, 1, 2)
        options = {(lr,s): (None, {"validation_pct":v}) for lr,v in ((.0001,90.),(.001,91.)) for s in seeds}
        self.assertIsNone(identified(options,rates,seeds))
        options[.01,0] = (None, {"status":"nonfinite", "validation_pct":None})
        self.assertEqual(identified(options,rates,seeds), .001)
        del options[.0001,2]
        self.assertIsNone(identified(options,rates,seeds))

    def test_oxford_selection_keeps_the_original_validation_snapshot_after_interruption(self):
        from reproduction.ssl_identified_arm import record_selection

        first = [dict(seed=0, outcome="nonfinite"), dict(seed=1, outcome="pending")]
        later = [dict(seed=0, outcome="nonfinite"), dict(seed=1, outcome="finite")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            record_selection(path, "unimodal", .001, {"first": "a"}, first)
            decision = (path / "selection.json").read_bytes()
            hashes, rows = record_selection(path, "unimodal", .001, {"first": "a", "later": "b"}, later)
            self.assertEqual(hashes, {"first": "a"})
            self.assertEqual(rows[1]["outcome"], "pending")
            self.assertEqual(decision, (path / "selection.json").read_bytes())
            with self.assertRaises(ValueError):
                record_selection(path, "unimodal", .001, {"first": "changed"}, later)

    def test_table1_grid_selects_only_rates_with_a_finite_score_for_every_seed(self):
        from reproduction.ssl_grid import best_rate

        seeds, rates = (0, 1, 2), (.0001, .001, .01)
        scores = ((60., 60., 60.), (62., 57., 58.), (99., None, 99.))
        options = {(lr, s): (None, {"validation_pct": scores[i][s]}) for i, lr in enumerate(rates) for s in seeds}
        self.assertEqual(best_rate(options, rates, seeds), .0001)
        options[.01, 1] = (None, {"validation_pct":float("nan")})
        self.assertEqual(best_rate(options, rates, seeds), .0001)
        with self.assertRaises(ValueError):
            best_rate(options, (.01,), seeds)

    def test_table1_divergence_requires_a_complete_checkpoint_and_observed_nonfinite_embeddings(self):
        from reproduction import ssl_grid

        config = dict(dataset="fixture", method="unimodal", epochs=1, seed=0, lr=.01, positions=2, image_dim=2, text_dim=2)
        images = [torch.ones(3, 2), torch.ones(2, 2), torch.ones(1, 2)]
        labels = [np.zeros(len(x)) for x in images]
        model = torch.nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.fill_(float("nan"))

        def encode(encoder, inputs, device):
            return encoder(inputs).detach().numpy()

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.save(dict(completed_epochs=1, model=model.state_dict()), folder / "training-state.pt")
            with patch.object(ssl_grid.ssl_vision, "candidate", side_effect=ValueError("Input X contains NaN.")) as train, \
                    patch.object(ssl_grid.ssl_vision, "SequenceUML", return_value=torch.nn.Linear(2, 2)), \
                    patch.object(ssl_grid.ssl_vision, "image_embedding", side_effect=encode):
                result = ssl_grid.candidate(config, images, labels, [], torch.device("cpu"), folder)
                self.assertEqual(result["embeddings"]["train"]["affected_examples"], 3)
                self.assertEqual(result["embeddings"]["val"]["nonfinite_values"], 4)
                self.assertIsNone(result["validation_pct"])
                self.assertFalse((folder / "test.json").exists())
                self.assertEqual(result, ssl_grid.candidate(config, images, labels, [], torch.device("cpu"), folder))
                train.assert_called_once()

    def test_shift_image_blocks_resume_at_verified_boundaries_and_recompute_changed_input(self):
        from reproduction.shift_checkpoints import encode_blocks

        records = [(f"p{i}", i % 3, bytes([i])) for i in range(35)]
        encoded = []
        def encoder(batch):
            encoded.extend(r[0] for r in batch)
            return torch.tensor([[float(r[2][0])] for r in batch])
        def interrupted(batch):
            if batch[0][0] == "p18":
                raise InterruptedError("test interruption")
            return encoder(batch)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "domain/encoder/chunks/config"
            with self.assertRaises(InterruptedError):
                encode_blocks(iter(records), folder, 2, 1, interrupted)
            encoded.clear()
            rows, blocks, reused = encode_blocks(iter(records), folder, 2, 1, encoder)
            self.assertEqual(reused, 16)
            self.assertEqual(encoded, [r[0] for r in records[16:]])
            self.assertEqual([r["path"] for r in rows], [r[0] for r in records])
            torch.testing.assert_close(torch.cat(blocks).flatten(), torch.arange(35).float())
            records[20] = ("p20", 2, bytes([199]))
            encoded.clear()
            _, blocks, reused = encode_blocks(iter(records), folder, 2, 1, encoder)
            self.assertEqual(reused, 19)
            self.assertEqual(encoded, [r[0] for r in records[16:32]])
            self.assertEqual(torch.cat(blocks)[20].item(), 199.)

    def test_higher_shot_source_fills_each_class_without_using_heldout_or_excluded_photos(self):
        from reproduction.shift_budget_inputs import SEEDS, SHOTS, allocate

        independent = {0: ["s0"], 1: [f"s1-{i}" for i in range(13)]}
        matched = {c: [f"m{c}-{i}" for i in range(10)] for c in independent}
        eligible = set(matched[0] + matched[1]) - {"m0-0"}
        splits, tests, receipts = allocate(independent, matched, eligible)
        self.assertIn("m0-0", tests["8"])
        self.assertEqual([(r["shots"], r["validation"], r["matched_test"]) for r in receipts if r["imagenet_class"] == 0],
                         [(2, 2, 7), (4, 4, 3), (8, 2, 1)])
        for k in SHOTS:
            heldout = set(tests[str(k)])
            for seed in SEEDS:
                tr, va = (set(splits[f"{k}/{seed}/{p}"]) for p in ("train", "val"))
                self.assertEqual(len(tr), 2*k)
                self.assertFalse(tr & va or tr & heldout or va & heldout)
        self.assertLess(set(tests["8"]), set(tests["4"]))
        self.assertLess(set(tests["4"]), set(tests["2"]))

    def test_nested_esc_interval_resamples_shared_classes_together(self):
        from reproduction.esc_pair_selection import nested_interval

        limits = nested_interval({0: 2., 1: -2.}, {0: -3., 1: 3., 2: 0.})
        np.testing.assert_allclose(limits, [0., 0.], atol=1e-12)
        with self.assertRaises(ValueError):
            nested_interval({1: 2., 3: -2.}, {0: -3., 1: 3., 2: 0.})

    def test_esc_photo_shortages_minimally_reserve_the_same_heldout_set_for_all_folds(self):
        from reproduction.esc_dino_inputs import supplemental_splits, verify_splits
        rows = []
        for c, n in ((2, 2), (8, 9)):
            for source, count in (("supplemental", n), ("matched", 10)):
                for i in range(count):
                    key = f"{c}-{source}-{i}"
                    rows.append(dict(id=key, **{"class": c}, source=source, group=key, sha256=key))
        splits = supplemental_splits(rows, {2, 8})
        verify_splits(rows, splits, {2, 8})
        for k, expected_test in ((1, 20), (2, 18), (4, 14)):
            first = splits[f"{k}/1"]["test"]
            self.assertEqual(len(first), expected_test)
            for fold in range(1, 6):
                self.assertEqual(splits[f"{k}/{fold}"]["test"], first)
        train_id = splits["4/1"]["train"][0]
        test_id = splits["4/1"]["test"][0]
        members = {row["id"]: row for row in rows}
        members[train_id]["group"] = members[test_id]["group"]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            verify_splits(rows, splits, {2, 8})

    def test_selected_oxford_readout_requires_the_grids_own_predictions(self):
        from reproduction import table1_readout as readout
        from reproduction.common import file_hash
        from reproduction.report import write_csv

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "readout"
            dest.mkdir()
            items = {p: {"items": ["a", "b"], "labels": [0, 1]} for p in readout.PARTS}
            (dest / "items.json").write_text(json.dumps(items))
            features = {p: np.array([[-1.], [1.]]) for p in readout.PARTS}
            for name in ["raw", *(f"{arm}-{s}" for arm in readout.METHODS for s in range(3))]:
                readout.archive_probe(dest / (name + ".npz"), features, np.ones((1, 1)), np.zeros(1), [0, 1])
            baseline = root / "table1-paired/oxford_pets/lr-grid"
            baseline.mkdir(parents=True)
            rows = [dict(seed=s, item=name, label=y, unimodal=y, uml=y)
                    for s in range(3) for name, y in (("a", 0), ("b", 1))]
            path = baseline / "predictions.csv"
            with patch.object(readout, "OUT", root):
                for changed in (False, True):
                    rows[0]["uml"] = int(changed)
                    write_csv(path, rows, list(rows[0]))
                    (baseline / "summary.json").write_text(json.dumps({"evidence_sha256": {path.name: file_hash(path)}}))
                    if changed:
                        with self.assertRaises(AssertionError):
                            readout.replay(dest, "oxford_pets", "lr-grid")
                    else:
                        result = readout.replay(dest, "oxford_pets", "lr-grid")
                        self.assertEqual(result["historical_test_predictions_verified"], 12)
                        self.assertIsNone(result["meets_primary"])

    def test_video_clusters_keep_unequal_segment_counts_and_all_seeds(self):
        truth=np.zeros(3,dtype=int)
        before=np.tile([0,0,1],(3,1))
        after=np.tile([1,1,0],(3,1))
        predictions={"unimodal":before,"uml":after}
        items=[{"source_video":name} for name in ("a","a","b")]
        counts,rows=affect_pairs.videos(items,truth,predictions)
        self.assertEqual(counts["videos"],2)
        self.assertAlmostEqual(counts["gain_pp"],-100/3)
        self.assertAlmostEqual(counts["equal_video_gain_pp"],0.)
        self.assertEqual(len(rows),6)
        self.assertEqual(affect_pairs.videos([{"source_video":""}]*3,truth,predictions),(None,[]))

    def test_breed_interval_filters_the_species_and_retains_all_its_images(self):
        from reproduction.oxford_breeds import breed_interval
        labels=np.array([7,7,12,13])
        delta=np.tile([1,1,-1,-1],(3,1))
        result=breed_interval(delta,labels,np.isin(labels,[7,12]))
        self.assertAlmostEqual(result["gain_pp"],100/3)
        self.assertAlmostEqual(result["equal_breed_gain_pp"],0.)
        self.assertEqual((result["breeds_improved"],result["breeds_decreased"],result["images"]),(1,1,3))
        subset=breed_interval(delta,labels,np.array([True,False,True,False]))
        self.assertEqual((subset["images"],subset["gain_pp"]),(2,0.))

    def test_causal_class_token_subtraction_recovers_the_spatial_mean(self):
        from reproduction.oxford_pooling import patch_means
        class Causal:
            def encode(self,x,modality):
                return x.cumsum(1)/torch.arange(1,x.shape[1]+1,device=x.device)[None,:,None]
        rng=np.random.default_rng(3)
        tokens=rng.normal(size=(7,257,4)).astype("float32")
        output=Causal().encode(torch.from_numpy(tokens),"image").numpy()
        values,errors=patch_means(Causal(),tokens[:,0].copy(),output.mean(1),tokens,torch.device("cpu"))
        np.testing.assert_allclose(values,output[:,1:].mean(1),atol=1e-6)
        self.assertLess(max(errors),1e-6)

    def test_selection_excludes_the_evaluated_seed_and_retains_first_ties(self):
        evidence=[]
        for method in ("unimodal","uml"):
            for width,counts in ((10,(1,1,7)),(40,(4,4,1))):
                for seed,score in enumerate(counts):
                    evidence.append(dict(method=method,seed=seed,lr=.0001,zdim=width,warm_epochs=0,n_val=10,
                                         release_correct=score,candidate=f"{method}-{width}-{seed}"))
        selected={(r["method"],r["rule"],r["seed"]):r for r in mustard_selection.select(evidence)}
        self.assertEqual(selected["uml","shared",0]["width"],10)
        self.assertEqual(selected["uml","shared",0]["validation_ties"],2)
        self.assertEqual(selected["unimodal","per_seed",2]["width"],10)
        self.assertEqual(selected["unimodal","other_two_seeds",2]["width"],40)

    def test_text_tuning_waits_for_decoder_memory_and_uses_ready_control(self):
        jobs=[(method,["text-tuning","--datasets","stanford_cars","--methods",method,"--seeds","1"])
              for method in ("unfrozen","frozen")]
        state={name:{"state":"queued","arguments":args} for name,args in jobs}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(queue,"OUT",root), patch.object(Path,"read_text",side_effect=[
                        f"MemAvailable: {10*1024**2} kB",f"MemAvailable: {60*1024**2} kB"]):
                sequence=[name for name,_ in queue.text_tuning_jobs(jobs,state,root)]
        self.assertEqual(sequence,["frozen","unfrozen"])

    def test_bert_vision_shared_prefix_and_staged_unfreezing(self):
        import contextlib
        import json
        from transformers import BertConfig
        from reproduction import bert_vision, bert_vision_data, bert_vision_run
        cfg=BertConfig(hidden_size=8,num_hidden_layers=1,num_attention_heads=2,intermediate_size=16,
                       hidden_dropout_prob=.1,attention_probs_dropout_prob=.1)
        def tiny(init,seed,device):
            return bert_vision.PatchClassifier(cfg,2,seed,device),{}
        torch.manual_seed(500)
        data=[(torch.rand(3,224,224),i%2) for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as mocks:
            base=Path(tmp)
            for obj,name,value in ((bert_vision_data,"BASE",base),(bert_vision,"make",tiny),
                                   (bert_vision_run,"STEPS",4),(bert_vision_run,"WARM_STEPS",2),(bert_vision_run,"BATCH",2)):
                mocks.enter_context(patch.object(obj,name,value))
            args=("supplemental","raw-source",data,torch.device("cpu"),1)
            bert_vision_run.train("scratch",1,"frozen",2,*args)
            folder=base/"supplemental/runs/scratch/seed-1"
            prefix=torch.load(folder/"step-2000.pt",weights_only=True)
            self.assertEqual(prefix["step"],2)
            self.assertNotIn("encoder",prefix["model"])
            bert_vision_run.train("scratch",1,"unfreeze_after_2000",4,*args)
            bert_vision_run.train("scratch",1,"frozen",4,*args)
            frozen,staged=(json.loads((folder/r/"fit.json").read_text()) for r in bert_vision_run.REGIMES)
            self.assertEqual(frozen["prefix_sha256"],staged["prefix_sha256"])
            self.assertEqual(frozen["identity"],staged["identity"])
            item=torch.load(folder/"unfreeze_after_2000/model.pt",weights_only=True)
            original,_=tiny("scratch",1,torch.device("cpu"))
            self.assertTrue(any(not torch.equal(weight,original.encoder.state_dict()[name])
                                for name,weight in item["encoder"].items()))
            self.assertEqual(bert_vision.verify_forward(original,data[0][0][None])["tokens"],197)

    def test_masked_predictions_keep_original_class_ids(self):
        cfg=dict(seed=1,aligned_encoder="clip_vit_b16",image_dim=2,classes=1000,logit=0.)
        model=vision.make_probe(cfg,torch.device("cpu"))
        with torch.no_grad():
            model.head.weight.fill_(-1)
            model.head.weight[17]=torch.tensor([1.,0.])
            model.head.weight[808]=torch.tensor([0.,1.])
            model.head.weight[900]=torch.tensor([2.,2.])
        pred,ties=shift_evaluation.predict(model,torch.eye(2),[17,808],torch.device("cpu"))
        self.assertEqual(pred["domain"].tolist(),[17,808])
        self.assertEqual(pred["all1000"].tolist(),[900,900])
        self.assertEqual(ties,{"domain":0,"all1000":0})

    def test_dino_projected_readout_on_restricted_label_space(self):
        cfg=dict(seed=3,image_dim=2,text_dim=3,classes=1000,method="uml",learn_scale=True)
        model=vision.make_probe(cfg,torch.device("cpu"))
        with torch.no_grad():
            model.project.weight.copy_(torch.tensor([[1.,0.],[0.,2.],[.5,.5]]))
            model.head.weight.zero_()
            model.head.weight[16,0]=-1
            model.head.weight[900,1]=-1
            model.img_scale.fill_(-2.)
        output,ties=shift_dino.classify(model,torch.eye(2),np.array([16,900]),torch.device("cpu"))
        self.assertEqual(output["domain"].tolist(),[16,900])
        self.assertEqual(output["all1000"].tolist(),[16,900])
        self.assertEqual(sum(ties.values()),0)

    def test_micro_accuracy_and_macro_accuracy_on_unequal_classes(self):
        y=np.array([6,6,6,22])
        before=np.tile([6,6,6,6],(3,1))
        after=np.tile([22,22,22,22],(3,1))
        row=shift_evaluation.paired_gain(y,before,after)
        self.assertAlmostEqual(row["gain_pp"],-50.)
        self.assertAlmostEqual(row["macro_gain_pp"],0.)
        self.assertLess(row["low_pp"],row["gain_pp"])
        self.assertGreater(row["high_pp"],row["gain_pp"])

    def test_duplicate_components_include_indirect_matches(self):
        links={"a":["b"],"z":["c","d"],"d":["b"],"independent":["x"]}
        groups=shift_support.components(links)
        self.assertEqual(len({groups[n] for n in "abcdz"}),1)
        self.assertEqual(groups["independent"],groups["x"])
        self.assertNotEqual(groups["x"],groups["z"])

    def test_published_vector_bars_match_checked_reference(self):
        pdf=Path(__file__).resolve().parents[2]/"Stronger Unimodal Models.pdf"
        if not pdf.is_file():
            self.skipTest("The supplied paper PDF is unavailable in this checkout")
        with Path(shift_reference.__file__).with_name("shift_figure_reference.csv").open(newline="") as stream:
            expected=list(csv.DictReader(stream))
        actual=[{k:str(v) for k,v in row.items()} for row in shift_reference.extract(pdf)]
        self.assertEqual(actual,expected)
        self.assertEqual(len(actual),70)
        from reproduction import bert_vision_reference
        with Path(bert_vision_reference.__file__).with_suffix(".csv").open(newline="") as stream:
            expected_bert=list(csv.DictReader(stream))
        bars=bert_vision_reference.extract(pdf)
        self.assertEqual([{k:str(v) for k,v in r.items()} for r in bars],expected_bert)


if __name__=="__main__":
    unittest.main()
