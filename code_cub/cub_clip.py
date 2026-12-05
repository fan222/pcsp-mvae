"""Shared utilities for an offline, frozen CLIP evaluator on CUB."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


MODEL_ID = "openai/clip-vit-base-patch16"
CAPTIONS_PER_IMAGE = 10
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CUBRecord:
    image: Path
    class_name: str
    captions: Tuple[str, ...]


@dataclass(frozen=True)
class SanityPair:
    image: Path
    caption: str
    caption_source_image: Path
    caption_source_class: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_model_files(model_dir: Path) -> Iterator[Path]:
    for path in sorted(model_dir.rglob("*")):
        if (
            path.is_file()
            and ".cache" not in path.parts
            and path.name != "weights_manifest.json"
        ):
            yield path


def write_weight_manifest(model_dir: Path, revision: str | None = None) -> Path:
    files = [
        {
            "path": path.relative_to(model_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in iter_model_files(model_dir)
    ]
    manifest = {
        "model_id": MODEL_ID,
        "revision": revision,
        "provenance": "download revision supplied" if revision else "user-supplied local files; remote revision not verified",
        "architecture": "CLIP ViT-B/16",
        "files": files,
    }
    output = model_dir / "weights_manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def verify_weight_manifest(model_dir: Path) -> dict:
    manifest_path = model_dir / "weights_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run verify_weights.py to freeze the local checkpoint first: {model_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = model_dir / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
    actual = {path.relative_to(model_dir).as_posix() for path in iter_model_files(model_dir)}
    if actual != {item["path"] for item in manifest["files"]}:
        raise ValueError("Checkpoint file list changed since the manifest was created")
    return manifest


def load_cub_split(data_dir: Path, split: str) -> List[CUBRecord]:
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    image_root = data_dir / split
    caption_name = "text_trainvalclasses.txt" if split == "train" else "text_testclasses.txt"
    caption_path = data_dir / caption_name
    if not image_root.is_dir() or not caption_path.is_file():
        raise FileNotFoundError(f"Incomplete CUB split under {data_dir}")

    image_paths = [
        path
        for class_dir in sorted(p for p in image_root.iterdir() if p.is_dir())
        for path in sorted(class_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    captions = [line.strip() for line in caption_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = len(image_paths) * CAPTIONS_PER_IMAGE
    if len(captions) != expected:
        raise ValueError(
            f"{caption_path} has {len(captions)} non-empty lines; expected "
            f"{len(image_paths)} images x {CAPTIONS_PER_IMAGE} = {expected}"
        )
    return [
        CUBRecord(
            image=image,
            class_name=image.parent.name,
            captions=tuple(captions[index * CAPTIONS_PER_IMAGE : (index + 1) * CAPTIONS_PER_IMAGE]),
        )
        for index, image in enumerate(image_paths)
    ]


def load_pairs_csv(path: Path) -> List[Tuple[Path, str]]:
    pairs: List[Tuple[Path, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"image", "caption"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain image and caption columns")
        for row_number, row in enumerate(reader, start=2):
            image = Path(row["image"])
            if not image.is_absolute():
                image = path.parent / image
            caption = row["caption"].strip()
            if not image.is_file():
                raise ValueError(f"Invalid pair at CSV row {row_number}: {image}")
            pairs.append((image, caption))
    if not pairs:
        raise ValueError("No image-caption pairs found")
    return pairs


class FrozenCLIPEvaluator:
    """CLIP cosine similarity with fixed preprocessing and no network access."""

    def __init__(self, model_dir: Path, device: str = "auto") -> None:
        self.manifest = verify_weight_manifest(model_dir)
        self.manifest_sha256 = sha256(model_dir / "weights_manifest.json")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        # Pin the legacy/slow image processor explicitly. Its resize and crop behavior is
        # part of the evaluator definition and must not change with Transformers upgrades.
        self.processor = CLIPProcessor.from_pretrained(
            str(model_dir), local_files_only=True, use_fast=False
        )
        self.model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True)
        config = self.model.config
        if (config.vision_config.patch_size, config.vision_config.hidden_size,
                config.vision_config.num_hidden_layers, config.projection_dim,
                config.vision_config.image_size, config.text_config.max_position_embeddings
                ) != (16, 768, 12, 512, 224, 77):
            raise ValueError("Checkpoint does not have the expected ViT-B/16 architecture")
        self.model.requires_grad_(False).eval().to(self.device)

    def metadata(self) -> dict:
        import transformers
        import PIL
        return {
            "model_id": MODEL_ID,
            "checkpoint_manifest_sha256": self.manifest_sha256,
            "checkpoint_files": self.manifest["files"],
            "remote_revision": self.manifest["revision"],
            "provenance": self.manifest.get("provenance", "unspecified"),
            "use_fast": False,
            "image_processor": self.processor.image_processor.to_dict(),
            "text_max_length": 77,
            "text_truncation": True,
            "tf32": False if self.device.type == "cuda" else None,
            "dtype": "float32",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "Pillow": PIL.__version__,
            "numpy": np.__version__,
            "device": str(self.device),
        }

    @torch.inference_mode()
    def encode_pairs(
        self,
        pairs: Sequence[Tuple[Path, str]],
        batch_size: int = 32,
        image_size: int | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if batch_size < 1 or not pairs:
            raise ValueError("Use a positive batch size and at least one pair")
        if image_size is not None and image_size < 1:
            raise ValueError("image_size must be positive")
        image_batches: List[np.ndarray] = []
        text_batches: List[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            images = []
            for path, _ in batch:
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    if image_size is not None:
                        rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
                    images.append(rgb)
            inputs = self.processor(
                text=[caption for _, caption in batch],
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {name: value.to(self.device) for name, value in inputs.items()}
            outputs = self.model(**inputs)
            image_features = torch.nn.functional.normalize(outputs.image_embeds.float(), dim=-1)
            text_features = torch.nn.functional.normalize(outputs.text_embeds.float(), dim=-1)
            batch_scores = (image_features * text_features).sum(dim=-1).cpu().numpy()
            if not np.isfinite(batch_scores).all():
                raise ValueError(f"Non-finite CLIP scores in batch starting at {start}")
            image_batches.append(image_features.cpu().numpy())
            text_batches.append(text_features.cpu().numpy())
            if (start // batch_size + 1) % 20 == 0 or start + batch_size >= len(pairs):
                print(f"Encoded {min(start + batch_size, len(pairs))}/{len(pairs)} pairs", flush=True)
        return np.concatenate(image_batches), np.concatenate(text_batches)

    def score_pairs(
        self,
        pairs: Sequence[Tuple[Path, str]],
        batch_size: int = 32,
        image_size: int | None = None,
    ) -> np.ndarray:
        images, texts = self.encode_pairs(pairs, batch_size, image_size)
        return np.sum(images * texts, axis=1)


def make_sanity_pairs(
    records: Sequence[CUBRecord],
    seed: int,
    limit: int | None = None,
) -> Tuple[List[CUBRecord], dict[str, List[SanityPair]]]:
    rng = random.Random(seed)
    selected = list(records)
    rng.shuffle(selected)
    if limit is not None:
        if limit < 2:
            raise ValueError("limit must be at least two")
        selected = selected[:limit]
    selected.sort(key=lambda record: (record.class_name, record.image.name))

    captions = [record.captions[rng.randrange(CAPTIONS_PER_IMAGE)] for record in selected]
    by_class: dict[str, List[int]] = {}
    for index, record in enumerate(selected):
        by_class.setdefault(record.class_name, []).append(index)
    if any(len(indices) < 2 for indices in by_class.values()):
        raise ValueError("Each selected class needs at least two images; increase --limit")

    same_class_source = list(range(len(selected)))
    for indices in by_class.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        rotated = shuffled[1:] + shuffled[:1]
        for destination, source in zip(shuffled, rotated):
            same_class_source[destination] = source

    class_names = sorted(by_class)
    if len(class_names) < 2:
        raise ValueError("Cross-class negatives need at least two classes")
    rng.shuffle(class_names)
    cross_class_source = list(range(len(selected)))
    ordered = []
    for class_name in class_names:
        indices = list(by_class[class_name])
        rng.shuffle(indices)
        ordered.extend(indices)
    offset = max(map(len, by_class.values()))
    if 2 * offset > len(selected):
        raise ValueError("A class has more than half the selected images; use a more balanced sample")
    rotated = ordered[offset:] + ordered[:offset]
    for destination, source in zip(ordered, rotated):
        cross_class_source[destination] = source
        assert selected[destination].class_name != selected[source].class_name

    def build(source_indices: Sequence[int]) -> List[SanityPair]:
        return [
            SanityPair(
                image=record.image,
                caption=captions[source],
                caption_source_image=selected[source].image,
                caption_source_class=selected[source].class_name,
            )
            for record, source in zip(selected, source_indices)
        ]

    groups = {
        "matched": build(list(range(len(selected)))),
        "same_class_mismatch": build(same_class_source),
        "cross_class_mismatch": build(cross_class_source),
    }
    return selected, groups


def bootstrap_mean_ci(values: np.ndarray, seed: int, repetitions: int = 2000) -> Tuple[float, float]:
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Cannot bootstrap empty/non-finite scores")
    rng = np.random.default_rng(seed)
    chunk = 200
    means = []
    for start in range(0, repetitions, chunk):
        count = min(chunk, repetitions - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means.append(values[indices].mean(axis=1))
    distribution = np.concatenate(means)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return float(low), float(high)
