#!/usr/bin/env python3
"""Recompute surface, reading, and semantic metrics for the JSUT sweep."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from ..asr_eval_metrics import (
    align_characters,
    diagnostic_normalize,
    reading_normalize,
    semantic_normalize,
    summarize_alignment,
)


CONDITION_FILES = OrderedDict(
    [
        (
            "direct_greedy",
            "direct-fp32-accuracy-cached-v1/reazon-fp32-greedy-accuracy-cached.jsonl",
        ),
        (
            "sherpa_beam4",
            "reazon-fp32-sherpa-modified-beam4-accuracy-only.jsonl",
        ),
        (
            "sherpa_beam8",
            "reazon-fp32-sherpa-modified-beam8-accuracy-only.jsonl",
        ),
        (
            "direct_state2",
            "direct-fp32-accuracy-cached-v1/reazon-fp32-state2-accuracy-cached.jsonl",
        ),
        (
            "direct_state4",
            "direct-fp32-accuracy-cached-v1/reazon-fp32-state4-accuracy-cached.jsonl",
        ),
        (
            "direct_state8",
            "direct-fp32-accuracy-cached-v1/reazon-fp32-state8-accuracy-cached.jsonl",
        ),
    ]
)

STATIC_MODEL = "hotchpotch/static-embedding-japanese"
STATIC_REVISION = "95b3d9c"
CONTEXTUAL_MODEL = "cl-nagoya/ruri-v3-30m"
CONTEXTUAL_REVISION = "24899e5"
BOOTSTRAP_SEED = 20_260_815
DEFAULT_PARAYOMI_SOURCE_IDENTITY = "local-checkout"


def public_source_identity(value: str) -> str:
    identity = value.strip()
    if not identity:
        raise argparse.ArgumentTypeError("source identity must not be empty")
    if "://" in identity or "/" in identity or "\\" in identity:
        raise argparse.ArgumentTypeError(
            "source identity must be a non-URL, non-path public label"
        )
    return identity


def sha256_texts(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_run(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if row.get("status") != "completed":
            raise ValueError(f"{path}:{line_number}: non-completed row: {row!r}")
        utterance_id = row["utterance_id"]
        if utterance_id in rows:
            raise ValueError(f"{path}: duplicate utterance_id {utterance_id}")
        rows[utterance_id] = row
    return rows


def load_and_validate_runs(
    dataset_dir: Path,
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
    runs: dict[str, dict[str, dict[str, Any]]] = {}
    hashes: dict[str, str] = {}
    for condition, relative_path in CONDITION_FILES.items():
        path = dataset_dir / relative_path
        runs[condition] = load_run(path)
        hashes[condition] = sha256_file(path)

    baseline = runs["direct_greedy"]
    utterance_ids = list(baseline)
    baseline_ids = set(utterance_ids)
    if len(utterance_ids) != 5000:
        raise ValueError(f"expected 5000 baseline rows, found {len(utterance_ids)}")

    for condition, run in runs.items():
        if set(run) != baseline_ids:
            missing = sorted(baseline_ids - set(run))[:5]
            extra = sorted(set(run) - baseline_ids)[:5]
            raise ValueError(
                f"{condition}: utterance IDs differ; missing={missing}, extra={extra}"
            )
        for utterance_id in utterance_ids:
            expected = baseline[utterance_id]
            actual = run[utterance_id]
            for field in ("reference", "duration_samples"):
                if actual[field] != expected[field]:
                    raise ValueError(
                        f"{condition}/{utterance_id}: {field} differs from baseline"
                    )

    return utterance_ids, runs, hashes


def calculate_text_metrics(
    references: list[str], hypotheses: list[str]
) -> tuple[dict[str, Any], list[dict[str, int]]]:
    if len(references) != len(hypotheses):
        raise ValueError("reference/hypothesis lengths differ")

    per_utterance: list[dict[str, int]] = []
    reference_characters = 0
    total_substitutions = 0
    total_deletions = 0
    total_insertions = 0
    exact = 0
    macro_rates: list[float] = []
    deletion_run_thresholds = {2: 0, 3: 0, 5: 0}
    leading_deletion_utterances = 0
    trailing_deletion_utterances = 0
    leading_deletion_edits = 0
    trailing_deletion_edits = 0

    for reference, hypothesis in zip(references, hypotheses, strict=True):
        summary = summarize_alignment(align_characters(reference, hypothesis))
        edits = (
            summary["substitutions"]
            + summary["deletions"]
            + summary["insertions"]
        )
        summary["edits"] = edits
        summary["reference_characters"] = len(reference)
        per_utterance.append(summary)

        reference_characters += len(reference)
        total_substitutions += summary["substitutions"]
        total_deletions += summary["deletions"]
        total_insertions += summary["insertions"]
        exact += reference == hypothesis
        macro_rates.append(edits / len(reference) if reference else float(edits > 0))
        for threshold in deletion_run_thresholds:
            deletion_run_thresholds[threshold] += (
                summary["max_deletion_run"] >= threshold
            )
        leading_deletion_utterances += summary["leading_deletions"] > 0
        trailing_deletion_utterances += summary["trailing_deletions"] > 0
        leading_deletion_edits += summary["leading_deletions"]
        trailing_deletion_edits += summary["trailing_deletions"]

    total_edits = total_substitutions + total_deletions + total_insertions
    count = len(references)
    result = {
        "reference_characters": reference_characters,
        "edits": total_edits,
        "micro_cer": total_edits / reference_characters,
        "macro_cer": float(np.mean(macro_rates)),
        "substitutions": total_substitutions,
        "deletions": total_deletions,
        "insertions": total_insertions,
        "substitution_rate": total_substitutions / reference_characters,
        "deletion_rate": total_deletions / reference_characters,
        "insertion_rate": total_insertions / reference_characters,
        "exact": exact,
        "exact_rate": exact / count,
        "leading_deletion_edits": leading_deletion_edits,
        "leading_deletion_utterances": leading_deletion_utterances,
        "trailing_deletion_edits": trailing_deletion_edits,
        "trailing_deletion_utterances": trailing_deletion_utterances,
        "max_deletion_run_ge_2": deletion_run_thresholds[2],
        "max_deletion_run_ge_3": deletion_run_thresholds[3],
        "max_deletion_run_ge_5": deletion_run_thresholds[5],
    }
    return result, per_utterance


def tree_manifest(path: Path) -> dict[str, Any]:
    files = []
    total_bytes = 0
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix()
        size = file_path.stat().st_size
        total_bytes += size
        files.append(
            {"path": relative, "bytes": size, "sha256": sha256_file(file_path)}
        )
    return {"total_bytes": total_bytes, "files": files}


def parayomi_identity(
    parayomi_repo: Path, model_dir: Path, source_identity: str
) -> dict[str, Any]:
    import subprocess

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=parayomi_repo, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--short"], cwd=parayomi_repo, text=True
    ).strip()
    return {
        "source_identity": source_identity,
        "commit": commit,
        "worktree_clean": not bool(status),
        "package_version": "0.3.0",
        "model_manifest": tree_manifest(model_dir),
        "options": {
            "use_ssml": False,
            "use_structured_normalization": True,
            "use_yomi_fixes": True,
            "forced_yomi_failure_policy": (
                "use Parayomi's plain-lattice _predict_plain_single path "
                "for the same text, then record it"
            ),
            "device": "cpu",
        },
    }


def calculate_yomi_cache(
    texts: list[str],
    parayomi_repo: Path,
    model_dir: Path,
    cache_path: Path,
    identity: dict[str, Any],
    seed_cache_path: Path | None = None,
    seed_identity: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    expected_key = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("identity_sha256") != expected_key:
            raise ValueError(f"parayomi cache identity mismatch: {cache_path}")
        readings: dict[str, str] = cache["readings"]
        fallbacks: dict[str, str] = cache.get("fallbacks", {})
    elif seed_cache_path is not None and seed_cache_path.exists():
        if seed_identity is None:
            raise ValueError("seed_identity is required with seed_cache_path")
        seed_key = hashlib.sha256(
            json.dumps(seed_identity, sort_keys=True).encode("utf-8")
        ).hexdigest()
        seed_cache = json.loads(seed_cache_path.read_text(encoding="utf-8"))
        if seed_cache.get("identity_sha256") != seed_key:
            raise ValueError(f"parayomi seed cache identity mismatch: {seed_cache_path}")
        if seed_cache.get("fallbacks"):
            raise ValueError(
                f"parayomi seed cache contains policy-dependent fallbacks: {seed_cache_path}"
            )
        readings = seed_cache["readings"]
        fallbacks = {}
        print(
            f"parayomi: seeded {len(readings)} regular readings from {seed_cache_path}",
            flush=True,
        )
    else:
        readings = {}
        fallbacks = {}

    missing = [text for text in texts if text not in readings]
    if not missing:
        return readings, fallbacks

    sys.path.insert(0, str(parayomi_repo))
    from parayomi import LatticePredictor

    print(f"parayomi: calculating {len(missing)} uncached texts", flush=True)
    predictor = LatticePredictor(model_dir, device="cpu")
    started = time.perf_counter()
    for index, text in enumerate(missing, 1):
        fallback_yomi: str | None = None
        results = None
        if text:
            try:
                results = predictor.predict(
                    text,
                    use_ssml=False,
                    use_structured_normalization=True,
                    use_yomi_fixes=True,
                )
            except ValueError as error:
                message = str(error)
                if not message.startswith("Forced yomi override failed"):
                    raise
                fallback_z = 0 if predictor.use_latent_mixture else None
                fallback_yomi = predictor._predict_plain_single(text, fallback_z).yomi
                fallbacks[text] = f"{message}; fallback=_predict_plain_single"
            if fallback_yomi is not None:
                readings[text] = fallback_yomi
            elif results:
                readings[text] = results[0].yomi
            else:
                raise RuntimeError(f"parayomi produced no result for {text!r}")
        else:
            readings[text] = ""

        if index % 100 == 0 or index == len(missing):
            write_json_atomic(
                cache_path,
                {
                    "schema_version": 1,
                    "identity_sha256": expected_key,
                    "readings": readings,
                    "fallbacks": fallbacks,
                },
            )
            elapsed = time.perf_counter() - started
            print(
                f"parayomi: {index}/{len(missing)} "
                f"({elapsed:.1f}s, fallbacks={len(fallbacks)})",
                flush=True,
            )
    return readings, fallbacks


def resolve_model_snapshot(
    repo_id: str,
    revision: str,
    cache_dir: Path,
    allow_patterns: list[str],
    local_files_only: bool,
) -> tuple[Path, str]:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=allow_patterns,
            local_files_only=local_files_only,
        )
    )
    return snapshot, snapshot.name


def calculate_embedding_cache(
    texts: list[str],
    repo_id: str,
    revision: str,
    snapshot: Path,
    cache_root: Path,
    batch_size: int,
    threads: int,
) -> tuple[np.ndarray, dict[str, int]]:
    safe_name = repo_id.replace("/", "--")
    cache_dir = cache_root / safe_name / revision
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "metadata.json"
    vectors_path = cache_dir / "vectors.npy"
    text_hash = sha256_texts(texts)

    if metadata_path.exists() and vectors_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("texts_sha256") == text_hash:
            vectors = np.load(vectors_path)
            if vectors.shape[0] != len(texts):
                raise ValueError(f"embedding cache row mismatch: {vectors_path}")
            return vectors, {text: index for index, text in enumerate(texts)}

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    print(f"{repo_id}: encoding {len(texts)} unique texts", flush=True)
    model = SentenceTransformer(str(snapshot), device="cpu")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32, copy=False)
    np.save(vectors_path, vectors)
    write_json_atomic(
        metadata_path,
        {
            "schema_version": 1,
            "repo_id": repo_id,
            "revision": revision,
            "texts_sha256": text_hash,
            "texts": len(texts),
            "dimensions": int(vectors.shape[1]),
            "normalized": True,
        },
    )
    return vectors, {text: index for index, text in enumerate(texts)}


def paired_counts(
    candidate: np.ndarray, baseline: np.ndarray, *, higher_is_better: bool
) -> dict[str, int]:
    if higher_is_better:
        wins = int(np.count_nonzero(candidate > baseline))
        losses = int(np.count_nonzero(candidate < baseline))
    else:
        wins = int(np.count_nonzero(candidate < baseline))
        losses = int(np.count_nonzero(candidate > baseline))
    return {"wins": wins, "losses": losses, "ties": len(candidate) - wins - losses}


def bootstrap_mean_delta_ci(
    delta: np.ndarray, samples: int, seed: int
) -> list[float]:
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(samples, dtype=np.float64)
    chunk_size = 100
    for start in range(0, samples, chunk_size):
        count = min(chunk_size, samples - start)
        indices = rng.integers(0, len(delta), size=(count, len(delta)))
        bootstrap_means[start : start + count] = delta[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return [float(low), float(high)]


def calculate_cosine_metrics(
    reference_texts: list[str],
    hypothesis_texts: dict[str, list[str]],
    vectors: np.ndarray,
    text_indices: dict[str, int],
    reference_weights: np.ndarray,
    bootstrap_samples: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    reference_vectors = vectors[[text_indices[text] for text in reference_texts]]
    cosine_by_condition: dict[str, np.ndarray] = {}
    for condition, texts in hypothesis_texts.items():
        hypothesis_vectors = vectors[[text_indices[text] for text in texts]]
        cosine_by_condition[condition] = np.einsum(
            "ij,ij->i", reference_vectors, hypothesis_vectors
        ).astype(np.float64)

    baseline = cosine_by_condition["direct_greedy"]
    results: dict[str, Any] = {}
    for condition, values in cosine_by_condition.items():
        paired = paired_counts(values, baseline, higher_is_better=True)
        delta = values - baseline
        results[condition] = {
            "mean": float(np.mean(values)),
            "reference_length_weighted_mean": float(
                np.average(values, weights=reference_weights)
            ),
            "p05": float(np.quantile(values, 0.05)),
            "p50": float(np.quantile(values, 0.50)),
            "p95": float(np.quantile(values, 0.95)),
            "paired_vs_greedy": paired,
            "mean_delta_vs_greedy": float(np.mean(delta)),
            "mean_delta_vs_greedy_bootstrap_95_ci": (
                [0.0, 0.0]
                if condition == "direct_greedy"
                else bootstrap_mean_delta_ci(
                    delta,
                    bootstrap_samples,
                    BOOTSTRAP_SEED
                    + list(CONDITION_FILES).index(condition),
                )
            ),
        }
    return results, cosine_by_condition


def run(args: argparse.Namespace) -> None:
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    utterance_ids, runs, output_hashes = load_and_validate_runs(dataset_dir)
    references = [runs["direct_greedy"][item]["reference"] for item in utterance_ids]
    hypotheses = {
        condition: [run[item]["hypothesis"] for item in utterance_ids]
        for condition, run in runs.items()
    }

    all_original_texts = list(
        dict.fromkeys(
            references
            + [text for condition in CONDITION_FILES for text in hypotheses[condition]]
        )
    )
    semantic_texts = {
        text: semantic_normalize(text) for text in all_original_texts
    }
    all_semantic_texts = list(dict.fromkeys(semantic_texts.values()))

    parayomi_repo = args.parayomi_repo.resolve()
    parayomi_model = args.parayomi_model.resolve()
    yomi_identity = parayomi_identity(
        parayomi_repo, parayomi_model, args.parayomi_source_identity
    )
    previous_yomi_identity = json.loads(json.dumps(yomi_identity))
    previous_yomi_identity["options"]["forced_yomi_failure_policy"] = (
        "retry the same text with use_structured_normalization=false "
        "and use_yomi_fixes=false, then record it"
    )
    readings, yomi_fallbacks = calculate_yomi_cache(
        all_original_texts,
        parayomi_repo,
        parayomi_model,
        output_dir / "cache" / "parayomi-readings-v4.json",
        yomi_identity,
        seed_cache_path=output_dir / "cache" / "parayomi-readings-v3.json",
        seed_identity=previous_yomi_identity,
    )

    print("resolving embedding models", flush=True)
    # Hugging Face snapshot paths contain the full repository name and commit.
    # Keep this close to the workspace target root to stay below Win32 MAX_PATH.
    model_cache = dataset_dir.parents[1] / "hf-cache"
    static_snapshot, static_resolved_revision = resolve_model_snapshot(
        args.static_model,
        args.static_revision,
        model_cache,
        ["*.json", "0_StaticEmbedding/*"],
        args.local_files_only,
    )
    contextual_snapshot, contextual_resolved_revision = resolve_model_snapshot(
        args.contextual_model,
        args.contextual_revision,
        model_cache,
        ["*.json", "*.model", "*.safetensors", "1_Pooling/*"],
        args.local_files_only,
    )

    embedding_cache_root = output_dir / "cache" / "embeddings"
    static_vectors, static_indices = calculate_embedding_cache(
        all_semantic_texts,
        args.static_model,
        static_resolved_revision,
        static_snapshot,
        embedding_cache_root,
        args.static_batch_size,
        args.threads,
    )
    contextual_vectors, contextual_indices = calculate_embedding_cache(
        all_semantic_texts,
        args.contextual_model,
        contextual_resolved_revision,
        contextual_snapshot,
        embedding_cache_root,
        args.contextual_batch_size,
        args.threads,
    )

    normalized_references = [diagnostic_normalize(text) for text in references]
    semantic_references = [semantic_texts[text] for text in references]
    semantic_hypotheses = {
        condition: [semantic_texts[text] for text in texts]
        for condition, texts in hypotheses.items()
    }
    reference_weights = np.asarray(
        [max(1, len(text)) for text in normalized_references], dtype=np.float64
    )

    static_metrics, static_cosines = calculate_cosine_metrics(
        semantic_references,
        semantic_hypotheses,
        static_vectors,
        static_indices,
        reference_weights,
        args.bootstrap_samples,
    )
    contextual_metrics, contextual_cosines = calculate_cosine_metrics(
        semantic_references,
        semantic_hypotheses,
        contextual_vectors,
        contextual_indices,
        reference_weights,
        args.bootstrap_samples,
    )

    raw_results: dict[str, Any] = {}
    diagnostic_results: dict[str, Any] = {}
    reading_results: dict[str, Any] = {}
    per_condition: dict[str, dict[str, list[dict[str, int]]]] = {}
    normalized_yomi_references = [
        reading_normalize(readings[text]) for text in references
    ]

    for condition, condition_hypotheses in hypotheses.items():
        raw_result, raw_per = calculate_text_metrics(references, condition_hypotheses)
        diagnostic_hypotheses = [
            diagnostic_normalize(text) for text in condition_hypotheses
        ]
        diagnostic_result, diagnostic_per = calculate_text_metrics(
            normalized_references, diagnostic_hypotheses
        )
        yomi_hypotheses = [
            reading_normalize(readings[text]) for text in condition_hypotheses
        ]
        reading_result, reading_per = calculate_text_metrics(
            normalized_yomi_references, yomi_hypotheses
        )
        reading_result["surface_mismatch_reading_exact"] = sum(
            reference != hypothesis and yomi_reference == yomi_hypothesis
            for reference, hypothesis, yomi_reference, yomi_hypothesis in zip(
                normalized_references,
                diagnostic_hypotheses,
                normalized_yomi_references,
                yomi_hypotheses,
                strict=True,
            )
        )
        raw_results[condition] = raw_result
        diagnostic_results[condition] = diagnostic_result
        reading_results[condition] = reading_result
        per_condition[condition] = {
            "raw": raw_per,
            "diagnostic": diagnostic_per,
            "reading": reading_per,
        }

    baseline_diagnostic_edits = np.asarray(
        [item["edits"] for item in per_condition["direct_greedy"]["diagnostic"]]
    )
    baseline_reading_edits = np.asarray(
        [item["edits"] for item in per_condition["direct_greedy"]["reading"]]
    )
    paired: dict[str, Any] = {}
    for condition in CONDITION_FILES:
        diagnostic_edits = np.asarray(
            [item["edits"] for item in per_condition[condition]["diagnostic"]]
        )
        reading_edits = np.asarray(
            [item["edits"] for item in per_condition[condition]["reading"]]
        )
        diagnostic_texts = [
            diagnostic_normalize(text) for text in hypotheses[condition]
        ]
        baseline_texts = [
            diagnostic_normalize(text) for text in hypotheses["direct_greedy"]
        ]
        condition_yomi = [reading_normalize(readings[text]) for text in hypotheses[condition]]
        baseline_yomi = [
            reading_normalize(readings[text])
            for text in hypotheses["direct_greedy"]
        ]
        paired[condition] = {
            "diagnostic_vs_greedy": paired_counts(
                diagnostic_edits, baseline_diagnostic_edits, higher_is_better=False
            ),
            "reading_vs_greedy": paired_counts(
                reading_edits, baseline_reading_edits, higher_is_better=False
            ),
            "surface_loss_reading_win": int(
                np.count_nonzero(
                    (diagnostic_edits > baseline_diagnostic_edits)
                    & (reading_edits < baseline_reading_edits)
                )
            ),
            "surface_win_reading_loss": int(
                np.count_nonzero(
                    (diagnostic_edits < baseline_diagnostic_edits)
                    & (reading_edits > baseline_reading_edits)
                )
            ),
            "surface_diff_same_reading_vs_greedy": sum(
                candidate_surface != baseline_surface
                and candidate_reading == baseline_reading
                for candidate_surface, baseline_surface, candidate_reading, baseline_reading in zip(
                    diagnostic_texts,
                    baseline_texts,
                    condition_yomi,
                    baseline_yomi,
                    strict=True,
                )
            ),
        }

    comparisons: dict[str, Any] = {}
    for label, left, right in (
        ("direct_state4_vs_sherpa4", "direct_state4", "sherpa_beam4"),
        ("direct_state8_vs_sherpa8", "direct_state8", "sherpa_beam8"),
    ):
        left_surface = np.asarray(
            [item["edits"] for item in per_condition[left]["diagnostic"]]
        )
        right_surface = np.asarray(
            [item["edits"] for item in per_condition[right]["diagnostic"]]
        )
        left_reading = np.asarray(
            [item["edits"] for item in per_condition[left]["reading"]]
        )
        right_reading = np.asarray(
            [item["edits"] for item in per_condition[right]["reading"]]
        )
        left_yomi = [reading_normalize(readings[text]) for text in hypotheses[left]]
        right_yomi = [reading_normalize(readings[text]) for text in hypotheses[right]]
        static_delta = static_cosines[left] - static_cosines[right]
        contextual_delta = contextual_cosines[left] - contextual_cosines[right]
        comparisons[label] = {
            "left": left,
            "right": right,
            "diagnostic": paired_counts(
                left_surface, right_surface, higher_is_better=False
            ),
            "reading": paired_counts(
                left_reading, right_reading, higher_is_better=False
            ),
            "surface_different_reading_same": sum(
                diagnostic_normalize(left_text) != diagnostic_normalize(right_text)
                and left_read == right_read
                for left_text, right_text, left_read, right_read in zip(
                    hypotheses[left],
                    hypotheses[right],
                    left_yomi,
                    right_yomi,
                    strict=True,
                )
            ),
            "static_cosine": {
                "paired": paired_counts(
                    static_cosines[left],
                    static_cosines[right],
                    higher_is_better=True,
                ),
                "mean_delta_left_minus_right": float(np.mean(static_delta)),
                "mean_delta_bootstrap_95_ci": bootstrap_mean_delta_ci(
                    static_delta,
                    args.bootstrap_samples,
                    BOOTSTRAP_SEED + 100 + len(comparisons),
                ),
            },
            "ruri_v3_30m_cosine": {
                "paired": paired_counts(
                    contextual_cosines[left],
                    contextual_cosines[right],
                    higher_is_better=True,
                ),
                "mean_delta_left_minus_right": float(np.mean(contextual_delta)),
                "mean_delta_bootstrap_95_ci": bootstrap_mean_delta_ci(
                    contextual_delta,
                    args.bootstrap_samples,
                    BOOTSTRAP_SEED + 200 + len(comparisons),
                ),
            },
        }

    per_utterance_path = output_dir / "per-utterance.jsonl"
    with per_utterance_path.open("w", encoding="utf-8") as output:
        for index, utterance_id in enumerate(utterance_ids):
            row = {
                "utterance_id": utterance_id,
                "reference": references[index],
                "reference_yomi": normalized_yomi_references[index],
                "conditions": {},
            }
            for condition in CONDITION_FILES:
                row["conditions"][condition] = {
                    "hypothesis": hypotheses[condition][index],
                    "hypothesis_yomi": reading_normalize(
                        readings[hypotheses[condition][index]]
                    ),
                    "diagnostic_edits": per_condition[condition]["diagnostic"][index][
                        "edits"
                    ],
                    "reading_edits": per_condition[condition]["reading"][index][
                        "edits"
                    ],
                    "static_cosine": float(static_cosines[condition][index]),
                    "ruri_v3_30m_cosine": float(contextual_cosines[condition][index]),
                }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "schema_version": 1,
        "dataset": {
            "id": "jsut-basic5000-test-v1",
            "samples": len(utterance_ids),
            "manifest_sha256": sha256_file(dataset_dir / "manifest.json"),
            "output_sha256": output_hashes,
        },
        "normalization": {
            "diagnostic": "NFKC + lowercase + remove Unicode punctuation and whitespace",
            "reading": "parayomi result + diagnostic normalization",
            "semantic": "NFKC + lowercase + replace Unicode punctuation by boundaries + collapse whitespace",
            "alignment_tie_break": [
                "correct",
                "substitution",
                "deletion",
                "insertion",
            ],
        },
        "parayomi": {
            **yomi_identity,
            "forced_yomi_fallbacks": {
                "count": len(yomi_fallbacks),
                "items": [
                    {"text": text, "error": error}
                    for text, error in sorted(yomi_fallbacks.items())
                ],
            },
        },
        "embedding_models": {
            "static": {
                "repo_id": args.static_model,
                "requested_revision": args.static_revision,
                "resolved_revision": static_resolved_revision,
                "snapshot_manifest": tree_manifest(static_snapshot),
            },
            "contextual": {
                "repo_id": args.contextual_model,
                "requested_revision": args.contextual_revision,
                "resolved_revision": contextual_resolved_revision,
                "snapshot_manifest": tree_manifest(contextual_snapshot),
            },
        },
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "seed": BOOTSTRAP_SEED,
            "statistic": "unweighted paired mean cosine delta",
        },
        "results": {
            condition: {
                "raw": raw_results[condition],
                "diagnostic": diagnostic_results[condition],
                "reading": reading_results[condition],
                "static_cosine": static_metrics[condition],
                "ruri_v3_30m_cosine": contextual_metrics[condition],
                "paired": paired[condition],
            }
            for condition in CONDITION_FILES
        },
        "cross_implementation_comparisons": comparisons,
        "per_utterance_sha256": sha256_file(per_utterance_path),
    }
    write_json_atomic(output_dir / "summary.json", summary)
    print(f"wrote {output_dir / 'summary.json'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parayomi-repo", type=Path, required=True)
    parser.add_argument("--parayomi-model", type=Path, required=True)
    parser.add_argument(
        "--parayomi-source-identity",
        type=public_source_identity,
        default=DEFAULT_PARAYOMI_SOURCE_IDENTITY,
        help=(
            "public, non-URL label recorded with the local Parayomi checkout "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument("--static-model", default=STATIC_MODEL)
    parser.add_argument("--static-revision", default=STATIC_REVISION)
    parser.add_argument("--contextual-model", default=CONTEXTUAL_MODEL)
    parser.add_argument("--contextual-revision", default=CONTEXTUAL_REVISION)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--static-batch-size", type=int, default=256)
    parser.add_argument("--contextual-batch-size", type=int, default=32)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
