"""Contiguous, unpadded, ordered token packing. No sampling or wraparound."""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .config import Workload
from .results import atomic_json, file_hash


def pack_tokens(chunks: Iterable[list[int]], seq_len: int, max_sequences: int) -> np.ndarray:
    if seq_len < 2 or max_sequences < 1:
        raise ValueError("Need length >= 2 and a positive number of sequences")
    pending = []
    sequences = []
    for chunk in chunks:
        pending.extend(chunk)
        offset = 0
        while len(pending) - offset >= seq_len:
            sequences.append(pending[offset : offset + seq_len])
            offset += seq_len
            if len(sequences) == max_sequences:
                return np.asarray(sequences, dtype=np.int64)
        pending = pending[offset:]
    if not sequences:
        raise ValueError("Not enough input tokens to form one sequence")
    return np.asarray(sequences, dtype=np.int64)


def prepare(workload: Workload, output: Path, sequences: int, cache_model: bool = False) -> dict:
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite packed cache: {output}")
    output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(workload.model_id, revision=workload.model_revision)
    if cache_model:
        snapshot_download(
            workload.model_id,
            revision=workload.model_revision,
            allow_patterns=["*.json", "*.safetensors"],
        )
    files = {}
    for split, count in (("train", sequences), ("validation", max(16, sequences // 10))):
        dataset = load_dataset(
            workload.dataset_id,
            workload.dataset_config,
            split=split,
            revision=workload.dataset_revision,
            streaming=False,
        )

        def chunks(dataset=dataset):
            for row in dataset:
                # Each source row is encoded separately, then concatenated with no added special tokens.
                yield tokenizer(row["text"], add_special_tokens=False, truncation=False)[
                    "input_ids"
                ]

        packed = pack_tokens(chunks(), workload.seq_len, count)
        path = output / f"{split}.npy"
        np.save(path, packed, allow_pickle=False)
        manifest = {
            "schema_version": 1,
            "dataset_id": workload.dataset_id,
            "dataset_config": workload.dataset_config,
            "dataset_revision": workload.dataset_revision,
            "tokenizer_id": workload.model_id,
            "tokenizer_revision": workload.model_revision,
            "split": split,
            "seq_len": workload.seq_len,
            "sequences": len(packed),
            "input_tokens": packed.size,
            "valid_next_token_targets": len(packed) * (workload.seq_len - 1),
            "sha256": file_hash(path),
            "processor_sha256": file_hash(__file__),
            "packing": "source row order; encode rows separately; no special tokens; contiguous; drop tail",
            "seed": workload.seed,
            "subset": "deterministic prefix, not the full split",
        }
        atomic_json(path.with_suffix(".manifest.json"), manifest)
        files[split] = manifest
    return files


def load_packed(workload: Workload, updates: int) -> tuple[np.ndarray, dict]:
    path = Path(workload.data_path)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    required = {
        "dataset_id": workload.dataset_id,
        "dataset_config": workload.dataset_config,
        "dataset_revision": workload.dataset_revision,
        "tokenizer_id": workload.model_id,
        "tokenizer_revision": workload.model_revision,
        "seq_len": workload.seq_len,
        "split": "train",
    }
    for key, value in required.items():
        if manifest.get(key) != value:
            raise ValueError(f"Packed manifest mismatch: {key}")
    if file_hash(path) != manifest["sha256"]:
        raise ValueError("Packed token file SHA256 mismatch")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.dtype != np.int64 or data.shape != (manifest["sequences"], workload.seq_len):
        raise ValueError("Packed array shape/dtype mismatch")
    if len(data) < updates * workload.effective_sequences:
        raise ValueError(
            "Insufficient packed data: prepare more sequences; no repetition is allowed"
        )
    return data, manifest
