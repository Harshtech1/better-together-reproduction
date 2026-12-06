"""Report appendix data identities and their effect on the held-out measurements."""
import json

from .common import file_hash


def checked(root, filename, evidence):
    path = root/filename
    if not path.is_file():
        return None
    run = json.loads(path.read_text())
    for name,key in evidence.items():
        if file_hash(path.parent/name)!=run[key]:
            raise ValueError(f"Changed appendix input evidence at {path.parent/name}")
    return run


def report_lines(root):
    base = root/"appendix-inputs"
    lines = []
    counts = checked(base,"table3/summary.json",{"comparison.csv":"comparison_sha256"})
    if counts:
        lines += [f"Across {counts['public_datasets']} public datasets, {counts['matched_fields']}/{counts['eligible_fields']} "
                  f"published class and split counts matched the raw image rosters and cached feature labels. SHA-256 over "
                  f"{counts['raw_images']:,} files identified {counts['cross_split_file_groups']} groups of byte-identical "
                  "images spanning official partitions. [Per-dataset counts and overlaps](appendix-inputs/table3/comparison.csv)", ""]
    examples = checked(base,"table4/summary.json",{"captions.csv":"comparison_sha256","printed-embeddings.pt":"printed_embeddings_sha256"})
    if examples:
        lines += [f"Of {examples['printed_examples']} Table 4 Oxford Pets descriptions, {examples['verbatim']} were verbatim in "
                  f"the released CuPL captions for that breed. Normalizing typography matched {examples['typography_normalized']}. "
                  f"Among all {examples['released_captions']:,} released caption embeddings, the nearest by cosine similarity had the "
                  f"printed breed for {examples['nearest_same_class']}/{examples['printed_examples']} examples. "
                  "[Caption rows and similarities](appendix-inputs/table4/captions.csv)", ""]
    for ds,name in (("oxford_pets","Oxford Pets"),("mustard","MUStARD")):
        item = checked(base,f"table1/{ds}/summary.json",{"sample-identities.csv":"identities_sha256"})
        if item:
            lines += [f"For {name}, {item['retained']:,}/{item['test_items']:,} test inputs remained after retaining one copy of each "
                      "exact visual input absent from training and validation and excluding conflicting labels. "
                      f"The Table 1 blend gained {item['gain_over_uml_pp']:+.2f} pp over UML on that roster. "
                      f"[Input identities](appendix-inputs/table1/{ds}/sample-identities.csv)", ""]
    for profile in ("pilot","paper"):
        run = checked(base,f"duplicates/{profile}/summary.json",{"comparison.csv":"comparison_sha256"})
        if run:
            label = "fixed settings" if profile=="pilot" else "validation grid"
            lines += [f"The Table 21 {label} replay covered {run['datasets']}/9 public datasets and "
                      f"{run['original_test_predictions']:,} original decisions. Filtering byte-identical images retained "
                      f"{run['retained']:,}/{run['held_out']:,} test items. The largest absolute change to the UML gain "
                      f"over the image-only arm was {run['max_uml_gain_change_pp']:.3f} pp, or "
                      f"{run['max_init_gain_change_pp']:.3f} pp for text-initialized UML. "
                      f"[Paired dataset results](appendix-inputs/duplicates/{profile}/comparison.csv)", ""]
    return ["## Verified image splits and Oxford Pets caption examples in Appendix B", "", *lines] if lines else []
