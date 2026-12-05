"""64x64 real-real CUB full-gallery retrieval reference using fixed human captions."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from cub_clip import FrozenCLIPEvaluator, load_cub_split, sha256
from fixed_test_protocol import validate_fixed_manifest
from retrieval_metrics import retrieval_metrics, random_retrieval_reference


def fixed_pairs(data_dir, pairs_path, seed):
    records = load_cub_split(data_dir, "test")
    if len(records) != 2933:
        raise ValueError(f"Expected exactly 2933 test images; found {len(records)}")
    if pairs_path is None:
        pairs_path = data_dir / 'cub_test_fixed_pairs.csv'
    validate_fixed_manifest(pairs_path)
    with pairs_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(records):
        raise ValueError("Fixed-pair manifest must contain exactly one row per test image")
    lookup = {r.image.resolve(): r for r in records}
    pairs, seen = [], set()
    for row in rows:
        image = Path(row["image"])
        if not image.is_absolute():
            image = data_dir / image
        key = image.resolve()
        if key not in lookup or key in seen:
            raise ValueError(f"Unknown or duplicate test image: {image}")
        record = lookup[key]
        caption = row.get("matched_caption", row.get("caption", ""))
        if row["class_name"] != record.class_name or caption not in record.captions:
            raise ValueError(f"Caption/class does not belong to this test image: {image}")
        seen.add(key)
        pairs.append((image, caption, record.class_name))
    return pairs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path('../../data_cub'))
    parser.add_argument("--model-dir", type=Path, default=Path('../../data_cub/clip_vit_base_patch16'))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixed-pairs", type=Path,
                        help="Canonical manifest; defaults to data-dir/cub_test_fixed_pairs.csv")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    pairs = fixed_pairs(args.data_dir, args.fixed_pairs, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "fixed_pairs.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "image", "caption", "class_name"])
        for index, (image, caption, label) in enumerate(pairs):
            writer.writerow([index, image.resolve().relative_to(args.data_dir.resolve()).as_posix(), caption, label])

    evaluator = FrozenCLIPEvaluator(args.model_dir, args.device)
    image_features, text_features = evaluator.encode_pairs(
        [(image, caption) for image, caption, _ in pairs], args.batch_size, image_size=64
    )
    similarity = image_features @ text_features.T
    labels = [label for _, _, label in pairs]
    metrics, details = retrieval_metrics(similarity, labels)
    result = {
        "reference_type": "real-real empirical reference; not a mathematical upper bound",
        "split": "test", "n_pairs": len(pairs), "n_classes": len(set(labels)),
        "gallery_size_per_direction": len(pairs), "image_size_before_clip": 64,
        "seed": args.seed, "evaluator": evaluator.metadata(),
        "fixed_pairs_sha256": sha256(manifest_path),
        "source_fixed_pairs_sha256": sha256(args.fixed_pairs) if args.fixed_pairs else None,
        "caption_file_sha256": sha256(args.data_dir / "text_testclasses.txt"),
        "class_counts": dict(sorted(Counter(labels).items())),
        "mean_clip_similarity": float(100 * np.diag(similarity).mean()),
        "metrics_percent": metrics,
        "uniform_random_reference_percent": random_retrieval_reference(labels),
        "instance_definition": "Original paired candidate appears in top K of all 2933 candidates",
        "class_definition": "At least one candidate of the query's species appears in top K of all 2933 candidates",
        "aggregation": "micro average over queries; class metric is a same-species hit, not ranking 50 class prototypes",
        "tie_break": "descending cosine; exact ties resolved by fixed candidate index ascending",
        "duplicate_caption_rows": len(pairs) - len(set(caption for _, caption, _ in pairs)),
    }
    with (args.output_dir / "query_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["direction", "query_index", "image", "class_name", "instance_rank", "class_rank",
                         "instance_hit_1", "instance_hit_5", "instance_hit_10",
                         "class_hit_1", "class_hit_5", "class_hit_10", "top10_candidate_indices"])
        for direction, data in details.items():
            for i, (image, _, label) in enumerate(pairs):
                ir, cr = int(data["instance_rank"][i]), int(data["class_rank"][i])
                writer.writerow([direction, i, image.resolve().relative_to(args.data_dir.resolve()).as_posix(), label,
                                 ir, cr, *[int(ir <= k) for k in (1, 5, 10)],
                                 *[int(cr <= k) for k in (1, 5, 10)],
                                 " ".join(map(str, data["top_indices"][i]))])
    np.savez_compressed(args.output_dir / "embeddings.npz", image=image_features, text=text_features)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mean_clip_similarity": result["mean_clip_similarity"],
                      "metrics_percent": metrics,
                      "uniform_random_reference_percent": result["uniform_random_reference_percent"]}, indent=2))


if __name__ == "__main__":
    main()
