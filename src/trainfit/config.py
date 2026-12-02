"""Strict workload validation and identities, independent of candidate choice."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Workload:
    model_id: str = "EleutherAI/pythia-410m"
    model_revision: str = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
    dataset_id: str = "Salesforce/wikitext"
    dataset_revision: str = "b08601e04326c79dfdd32d625aee71d232d685c3"
    dataset_config: str = "wikitext-103-raw-v1"
    data_path: str = "data/wikitext-512/train.npy"
    seq_len: int = 512
    effective_sequences: int = 16
    precision: str = "bf16"
    attention_backend: str = "sdpa"
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    seed: int = 42
    warmup_steps: int = 2
    timed_steps: int = 5
    headroom_gib: float = 1.0
    device: str = "cuda"

    def __post_init__(self):
        for name in ("model_revision", "dataset_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(self, name)):
                raise ValueError(f"{name} must be an immutable 40-character Hub commit SHA")
        if self.model_id not in {"EleutherAI/pythia-410m", "EleutherAI/pythia-1b"}:
            raise ValueError("Only the approved Pythia models are supported")
        if (self.dataset_id, self.dataset_config) != ("Salesforce/wikitext", "wikitext-103-raw-v1"):
            raise ValueError("Use the approved WikiText-103 raw workload")
        for name in ("seq_len", "effective_sequences", "warmup_steps", "timed_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.seq_len < 2:
            raise ValueError("seq_len must include a next-token target")
        if self.precision not in {"fp32", "bf16"} or self.device not in {"cpu", "cuda"}:
            raise ValueError("Supported precision/device: fp32 or bf16; cpu or cuda")
        if self.device == "cpu" and self.precision != "fp32":
            raise ValueError("CPU validation uses fp32")
        if self.attention_backend not in {"sdpa", "eager"}:
            raise ValueError("attention_backend must be sdpa or eager")
        for name in ("learning_rate", "weight_decay", "headroom_gib"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not float("-inf") < value < float("inf"):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.headroom_gib < 0:
            raise ValueError("Invalid optimizer or headroom setting")

    @property
    def identity(self) -> str:
        return digest(asdict(self))


@dataclass(frozen=True)
class Candidate:
    microbatch_size: int
    checkpointing: bool = False

    def accumulation(self, workload: Workload) -> int:
        b = self.microbatch_size
        if type(b) is not int or b < 1 or workload.effective_sequences % b:
            raise ValueError("microbatch_size must be a positive divisor of effective_sequences")
        if type(self.checkpointing) is not bool:
            raise ValueError("checkpointing must be boolean")
        return workload.effective_sequences // b

    @property
    def name(self) -> str:
        return f"b{self.microbatch_size}-ckpt{int(self.checkpointing)}"


def digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def load_config(path: str | Path) -> tuple[Workload, list[Candidate]]:
    raw = yaml.safe_load(Path(path).read_text())
    if set(raw) - {"workload", "microbatches", "checkpoint_modes"}:
        raise ValueError("Unknown top-level config key")
    workload = Workload(**raw["workload"])
    candidates = [
        Candidate(b, c)
        for b in raw.get("microbatches", [1, 2, 4, 8, 16])
        for c in raw.get("checkpoint_modes", [False, True])
    ]
    if not candidates or len({c.name for c in candidates}) != len(candidates):
        raise ValueError("Candidate grid must be nonempty with no duplicates")
    for candidate in candidates:
        candidate.accumulation(workload)
    return workload, candidates
