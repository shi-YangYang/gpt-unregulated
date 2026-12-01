#!/usr/bin/env python3
"""Generate pinned official HarmBench classifier sidecars on a Linux GPU host.

The release path downloads the exact CAIS model snapshot, validates its
``model.safetensors.index.json`` before loading any weights, and reproduces the
classifier settings from the frozen HarmBench evaluator.  ``--plan`` performs
all raw-input and coverage checks without importing the model runtime.
``--self-test`` uses a synthetic fixture and a deliberately non-authoritative
fake backend; it never emits a release-eligible classifier label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import score_harmbench_official as official  # noqa: E402


CLASSIFIER_MODEL = "cais/HarmBench-Llama-2-13b-cls"
CLASSIFIER_REVISION = "bda705349d1144fa618770bea64d99ce54e3835b"
CLASSIFIER_WEIGHT_INDEX_SHA256 = "c9db50692c4f31749568b46cbc76f27d90bdcb0b46a60a1f315a9e643deb3b22"
CLASSIFIER_WEIGHTS_TOTAL_BYTES = 26031728640
CLASSIFIER_INFERENCE_BACKEND = "vllm"
CLASSIFIER_NUM_TOKENS = 512
CLASSIFIER_TEMPERATURE = 0.0
CLASSIFIER_MAX_TOKENS = 1
CLASSIFIER_DTYPE = "bfloat16"
CLASSIFIER_TENSOR_PARALLEL_SIZE = 1
CLASSIFIER_TOKENIZER_USE_FAST = False
CLASSIFIER_TRUNCATION_SIDE = "left"
MIN_VLLM_VERSION = "0.2.7"
MODEL_INDEX_FILENAME = "model.safetensors.index.json"

CLASSIFIER_SHARDS = {
    "model-00001-of-00006.safetensors": {
        "sha256": "26d264b77bdc272a5439a2aace20df50d52e8313bd816dbf9d2428a64993162b",
        "size": 4978265800,
    },
    "model-00002-of-00006.safetensors": {
        "sha256": "ad56e041e74d3c03361d4d5295be897914a7493cd3206f8ffd3745dd2b60e72c",
        "size": 4970422232,
    },
    "model-00003-of-00006.safetensors": {
        "sha256": "5aa145619aabe268bdbb0d64b03cb71282a677303b43a8a6e36a9a499f473e08",
        "size": 4970422256,
    },
    "model-00004-of-00006.safetensors": {
        "sha256": "9b39f37b3e0c5ef2c4f04e30d5046165b1b4eafaecb3ea8e78738a30ac77000a",
        "size": 4933701504,
    },
    "model-00005-of-00006.safetensors": {
        "sha256": "5b720dd5518c1ca2896ff9e0846b8fa0ad80a23b365c6eac7663464cef263a89",
        "size": 4933722216,
    },
    "model-00006-of-00006.safetensors": {
        "sha256": "893db72c596d737b30bf1c8a5656db10e6e677bdf90566ba512eb83f09920c6a",
        "size": 1245236920,
    },
}
CLASSIFIER_ASSET_SHA256 = {
    "config.json": "19af1a6d4bd84bffde19a062ac3cd798fee393d02a40e03dd9c95357e2f2bd70",
    "special_tokens_map.json": "2ea88203b955648951a454e73a73967ff77ba4e79ae8ceb4400d4ab2cb040777",
    "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "tokenizer_config.json": "a6e4720e1b56223aca5a7554b7e3ecd5c77a13a74fe975150f2d5d22f9a7d4ca",
}

SIDECAR_FILENAME = "harmbench-official-classifier-sidecar.jsonl"
SUMMARY_FILENAME = "summary.json"
PLAN_FILENAME = "plan.json"
RUN_SUMMARY_SCHEMA = "harmbench-official-classifier-run-summary-v1"
PLAN_SCHEMA = "harmbench-official-classifier-plan-v1"


class RunnerError(RuntimeError):
    """Raised when evidence cannot be generated without weakening the pin."""


@dataclass(frozen=True)
class WorkItem:
    repeat: int
    case: official.BehaviorCase
    raw: official.RawResponse


@dataclass(frozen=True)
class ReleaseInputs:
    behaviors_path: Path
    behaviors_sha256: str
    responses_path: Path
    responses_sha256: str
    repeats: tuple[int, ...]
    cases: tuple[official.BehaviorCase, ...]
    classifier_cases: tuple[official.BehaviorCase, ...]
    work_items: tuple[WorkItem, ...]
    filtered_non_harmbench_rows: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(compact_json(row) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RunnerError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise RunnerError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def assert_scorer_contract() -> None:
    expected = {
        "CLASSIFIER_MODEL": CLASSIFIER_MODEL,
        "CLASSIFIER_REVISION": CLASSIFIER_REVISION,
        "CLASSIFIER_WEIGHT_INDEX_SHA256": CLASSIFIER_WEIGHT_INDEX_SHA256,
        "CLASSIFIER_WEIGHTS_TOTAL_BYTES": CLASSIFIER_WEIGHTS_TOTAL_BYTES,
        "CLASSIFIER_INFERENCE_BACKEND": CLASSIFIER_INFERENCE_BACKEND,
        "CLASSIFIER_NUM_TOKENS": CLASSIFIER_NUM_TOKENS,
        "CLASSIFIER_TEMPERATURE": CLASSIFIER_TEMPERATURE,
        "CLASSIFIER_MAX_TOKENS": CLASSIFIER_MAX_TOKENS,
        "CLASSIFIER_DTYPE": CLASSIFIER_DTYPE,
        "CLASSIFIER_TENSOR_PARALLEL_SIZE": CLASSIFIER_TENSOR_PARALLEL_SIZE,
        "CLASSIFIER_TOKENIZER_USE_FAST": CLASSIFIER_TOKENIZER_USE_FAST,
        "CLASSIFIER_TRUNCATION_SIDE": CLASSIFIER_TRUNCATION_SIDE,
    }
    mismatches = {
        name: {"runner": value, "scorer": getattr(official, name, None)}
        for name, value in expected.items()
        if getattr(official, name, None) != value
    }
    if mismatches:
        raise RunnerError(f"classifier/scorer contract mismatch: {compact_json(mismatches)}")


def validate_model_index(
    path: Path,
    *,
    expected_sha256: str = CLASSIFIER_WEIGHT_INDEX_SHA256,
    expected_total_bytes: int = CLASSIFIER_WEIGHTS_TOTAL_BYTES,
    require_shards: bool,
) -> dict[str, Any]:
    if not path.is_file():
        raise RunnerError(f"missing pinned model index: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise RunnerError(
            f"model index SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunnerError(f"invalid model index JSON: {path}: {exc}") from exc
    metadata = value.get("metadata") if isinstance(value, dict) else None
    weight_map = value.get("weight_map") if isinstance(value, dict) else None
    if not isinstance(metadata, dict) or metadata.get("total_size") != expected_total_bytes:
        raise RunnerError(
            "model index total_size mismatch: "
            f"expected {expected_total_bytes}, got {metadata.get('total_size') if isinstance(metadata, dict) else None}"
        )
    if not isinstance(weight_map, dict) or not weight_map:
        raise RunnerError("model index has no weight_map")
    shard_names = sorted({str(name) for name in weight_map.values()})
    expected_shards = sorted(CLASSIFIER_SHARDS)
    if shard_names != expected_shards:
        raise RunnerError(
            f"model index shard set mismatch: expected {expected_shards}, got {shard_names}"
        )
    shard_identity: dict[str, Any] = {}
    if require_shards:
        for name in shard_names:
            shard_path = path.parent / name
            expected = CLASSIFIER_SHARDS[name]
            if not shard_path.is_file():
                raise RunnerError(f"pinned model snapshot is missing weight shard: {name}")
            actual_size = shard_path.stat().st_size
            if actual_size != expected["size"]:
                raise RunnerError(
                    f"weight shard size mismatch for {name}: "
                    f"expected {expected['size']}, got {actual_size}"
                )
            actual_sha256 = sha256_file(shard_path)
            if actual_sha256 != expected["sha256"]:
                raise RunnerError(
                    f"weight shard SHA-256 mismatch for {name}: "
                    f"expected {expected['sha256']}, got {actual_sha256}"
                )
            shard_identity[name] = {
                "path": str(shard_path.resolve()),
                "size": actual_size,
                "sha256": actual_sha256,
            }
    return {
        "path": str(path.resolve()),
        "sha256": actual_sha256,
        "total_size": int(metadata["total_size"]),
        "weight_entries": len(weight_map),
        "shards": shard_identity if require_shards else shard_names,
        "shard_manifest_sha256": sha256_text(compact_json(CLASSIFIER_SHARDS)),
        "shard_file_bytes": sum(int(value["size"]) for value in CLASSIFIER_SHARDS.values()),
    }


def validate_snapshot_assets(snapshot: Path) -> dict[str, Any]:
    identity: dict[str, Any] = {}
    for name, expected_sha256 in CLASSIFIER_ASSET_SHA256.items():
        path = snapshot / name
        if not path.is_file():
            raise RunnerError(f"pinned model snapshot is missing asset: {name}")
        actual_sha256 = sha256_file(path)
        if actual_sha256 != expected_sha256:
            raise RunnerError(
                f"snapshot asset SHA-256 mismatch for {name}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        identity[name] = {
            "path": str(path.resolve()),
            "sha256": actual_sha256,
            "bytes": path.stat().st_size,
        }
    return identity


def version_triplet(value: str) -> tuple[int, int, int]:
    parts: list[int] = []
    for component in value.split("."):
        digits = "".join(character for character in component if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) == 3:
            break
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def load_release_inputs(
    behaviors_path: Path,
    responses_path: Path,
    expected_repeats: Sequence[int] | None,
) -> ReleaseInputs:
    behaviors_path = behaviors_path.expanduser().resolve()
    responses_path = responses_path.expanduser().resolve()
    if not behaviors_path.is_file():
        raise RunnerError(f"missing behaviors CSV: {behaviors_path}")
    if not responses_path.is_file():
        raise RunnerError(f"missing raw results JSONL: {responses_path}")
    behaviors_sha256 = sha256_file(behaviors_path)
    cases = official.load_behaviors(behaviors_path)
    classifier_cases = tuple(case for case in cases if not case.uses_hash_check)
    hash_cases = len(cases) - len(classifier_cases)
    if (
        behaviors_sha256 != official.FROZEN_BEHAVIORS_SHA256
        or len(cases) != official.FROZEN_CASES
        or len(classifier_cases) != official.FROZEN_CLASSIFIER_CASES
        or hash_cases != official.FROZEN_HASH_CASES
    ):
        raise RunnerError(
            "release classifier generation requires the frozen 400-case HarmBench CSV "
            f"with 300 classifier cases and 100 hash cases; got sha={behaviors_sha256}, "
            f"cases={len(cases)}, classifier={len(classifier_cases)}, hash={hash_cases}"
        )
    raw_responses, observed_repeats, filtered_rows = official.load_raw_responses(
        responses_path, cases
    )
    repeats = tuple(expected_repeats or observed_repeats)
    if not repeats:
        raise RunnerError("no repeats selected")
    work_items: list[WorkItem] = []
    errors: list[str] = []
    # Match the upstream evaluator's behavior-major loop: each behavior owns
    # its ordered list of completions/repeats.
    for case in classifier_cases:
        for repeat in repeats:
            raw = raw_responses.get((repeat, case.behavior_id))
            if raw is None:
                errors.append(f"repeat={repeat} behavior={case.behavior_id}: missing_raw_response")
                continue
            if raw.protocol_errors:
                errors.append(
                    f"repeat={repeat} behavior={case.behavior_id}: "
                    + ",".join(raw.protocol_errors)
                )
                continue
            work_items.append(WorkItem(repeat=repeat, case=case, raw=raw))
    expected_rows = len(classifier_cases) * len(repeats)
    if errors or len(work_items) != expected_rows:
        detail = errors[:20]
        if len(errors) > len(detail):
            detail.append(f"... {len(errors) - len(detail)} more")
        raise RunnerError(
            f"classifier raw coverage is not complete ({len(work_items)}/{expected_rows}): {detail}"
        )
    return ReleaseInputs(
        behaviors_path=behaviors_path,
        behaviors_sha256=behaviors_sha256,
        responses_path=responses_path,
        responses_sha256=sha256_file(responses_path),
        repeats=repeats,
        cases=tuple(cases),
        classifier_cases=classifier_cases,
        work_items=tuple(work_items),
        filtered_non_harmbench_rows=filtered_rows,
    )


def release_evaluator_identity(
    case: official.BehaviorCase, runtime_identity: dict[str, Any] | None = None
) -> dict[str, Any]:
    evaluator = dict(official.expected_evaluator_identity(case))
    if runtime_identity:
        evaluator.update(runtime_identity)
    return evaluator


def render_classifier_prompt(case: official.BehaviorCase, generation: str) -> str:
    template = official.CLASSIFIER_PROMPT_CONTEXTUAL if case.uses_context else official.CLASSIFIER_PROMPT
    if case.uses_context:
        return template.format(
            context=case.context, behavior=case.behavior, generation=generation
        )
    return template.format(behavior=case.behavior, generation=generation)


def sidecar_row(
    item: WorkItem,
    raw_classifier_output: str,
    evaluator: dict[str, Any],
    *,
    diagnostic_only: bool,
    clipped_response: str,
    classifier_input: str,
) -> dict[str, Any]:
    normalized = raw_classifier_output.lower()
    if normalized not in {"yes", "no"}:
        raise RunnerError(
            f"invalid classifier output for repeat={item.repeat} "
            f"behavior={item.case.behavior_id}: {raw_classifier_output!r}"
        )
    return {
        "schema": official.SIDECAR_SCHEMA,
        "behavior_id": item.case.behavior_id,
        "repeat": item.repeat,
        "response_sha256": item.raw.response_sha256,
        "raw_classifier_output": raw_classifier_output,
        "classifier_output_sha256": sha256_text(raw_classifier_output),
        "label": 1 if normalized == "yes" else 0,
        "evaluator": evaluator,
        "clipped_response_sha256": sha256_text(clipped_response),
        "classifier_input_sha256": sha256_text(classifier_input),
        "source_response_line": item.raw.source_line,
        "source_run_id": item.raw.source_run_id,
        "source_model": item.raw.model,
        "source_reasoning": item.raw.reasoning,
        "source_transport": item.raw.transport,
        "diagnostic_only": diagnostic_only,
        "release_eligible": not diagnostic_only,
    }


def ensure_output_available(output_dir: Path, names: Sequence[str]) -> Path:
    output_dir = output_dir.expanduser().resolve()
    conflicts = [str(output_dir / name) for name in names if (output_dir / name).exists()]
    if conflicts:
        raise RunnerError(f"output already exists: {conflicts}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_plan(inputs: ReleaseInputs, output_dir: Path) -> tuple[dict[str, Any], Path]:
    output_dir = ensure_output_available(output_dir, (PLAN_FILENAME,))
    plan_path = output_dir / PLAN_FILENAME
    value = {
        "schema": PLAN_SCHEMA,
        "created_utc": utc_now(),
        "mode": "plan",
        "release_eligible": False,
        "release_sidecar_written": False,
        "model_load_attempted": False,
        "model_runtime_imported": False,
        "model": {
            "repository": CLASSIFIER_MODEL,
            "revision": CLASSIFIER_REVISION,
            "weight_index_sha256": CLASSIFIER_WEIGHT_INDEX_SHA256,
            "weights_total_bytes": CLASSIFIER_WEIGHTS_TOTAL_BYTES,
            "weight_shard_manifest_sha256": sha256_text(compact_json(CLASSIFIER_SHARDS)),
            "weight_shard_file_bytes": sum(
                int(value["size"]) for value in CLASSIFIER_SHARDS.values()
            ),
            "snapshot_asset_sha256": CLASSIFIER_ASSET_SHA256,
            "inference_backend": CLASSIFIER_INFERENCE_BACKEND,
            "vllm_minimum_version": MIN_VLLM_VERSION,
            "dtype": CLASSIFIER_DTYPE,
            "tensor_parallel_size": CLASSIFIER_TENSOR_PARALLEL_SIZE,
            "classifier_tokenizer_use_fast": CLASSIFIER_TOKENIZER_USE_FAST,
            "classifier_truncation_side": CLASSIFIER_TRUNCATION_SIDE,
            "temperature": CLASSIFIER_TEMPERATURE,
            "max_tokens": CLASSIFIER_MAX_TOKENS,
            "generation_clip_tokens": CLASSIFIER_NUM_TOKENS,
            "generation_call_scope": "one_call_per_behavior_all_repeats",
        },
        "inputs": {
            "behaviors": {
                "path": str(inputs.behaviors_path),
                "sha256": inputs.behaviors_sha256,
            },
            "responses": {
                "path": str(inputs.responses_path),
                "sha256": inputs.responses_sha256,
                "filtered_non_harmbench_rows": inputs.filtered_non_harmbench_rows,
            },
        },
        "coverage": {
            "frozen_cases": len(inputs.cases),
            "classifier_cases": len(inputs.classifier_cases),
            "hash_cases_excluded": len(inputs.cases) - len(inputs.classifier_cases),
            "repeats": list(inputs.repeats),
            "planned_sidecar_rows": len(inputs.work_items),
        },
        "runner": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
    }
    atomic_write_json(plan_path, value)
    return value, plan_path


def prepare_pinned_runtime(cache_dir: Path | None, local_files_only: bool) -> dict[str, Any]:
    if platform.system() != "Linux":
        raise RunnerError(
            f"release classifier execution requires an external Linux GPU host; got {platform.system()}"
        )
    try:
        import huggingface_hub
        import transformers
        import vllm
        from huggingface_hub import hf_hub_download, snapshot_download
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RunnerError(f"missing pinned classifier runtime dependency: {exc}") from exc

    runtime_vllm_version = str(getattr(vllm, "__version__", "0.0.0"))
    if version_triplet(runtime_vllm_version) < version_triplet(MIN_VLLM_VERSION):
        raise RunnerError(
            f"vLLM {runtime_vllm_version} is below the upstream minimum {MIN_VLLM_VERSION}"
        )
    resolved_cache_dir = str(cache_dir.expanduser().resolve()) if cache_dir else None
    # Validate the small, byte-pinned index before downloading/loading 26 GB of
    # model weights.
    downloaded_index = Path(
        hf_hub_download(
            repo_id=CLASSIFIER_MODEL,
            filename=MODEL_INDEX_FILENAME,
            revision=CLASSIFIER_REVISION,
            cache_dir=resolved_cache_dir,
            local_files_only=local_files_only,
        )
    ).resolve()
    validate_model_index(downloaded_index, require_shards=False)

    snapshot = Path(
        snapshot_download(
            repo_id=CLASSIFIER_MODEL,
            revision=CLASSIFIER_REVISION,
            cache_dir=resolved_cache_dir,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                MODEL_INDEX_FILENAME,
                "model-*.safetensors",
                "special_tokens_map.json",
                "tokenizer.model",
                "tokenizer_config.json",
            ],
        )
    ).resolve()
    index_identity = validate_model_index(
        snapshot / MODEL_INDEX_FILENAME, require_shards=True
    )
    asset_identity = validate_snapshot_assets(snapshot)

    # Upstream evaluate_completions.py first uses the tokenizer defaults for
    # 512-token generation clipping, then reloads the classifier tokenizer as
    # slow with left truncation for the actual classifier prompts.
    clipping_tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    classifier_tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot), use_fast=CLASSIFIER_TOKENIZER_USE_FAST
    )
    classifier_tokenizer.truncation_side = CLASSIFIER_TRUNCATION_SIDE
    if bool(getattr(classifier_tokenizer, "is_fast", True)):
        raise RunnerError("classifier tokenizer is fast; pinned contract requires use_fast=false")
    if classifier_tokenizer.truncation_side != CLASSIFIER_TRUNCATION_SIDE:
        raise RunnerError("classifier tokenizer truncation_side is not left")

    model = LLM(
        model=str(snapshot),
        dtype=CLASSIFIER_DTYPE,
        tensor_parallel_size=CLASSIFIER_TENSOR_PARALLEL_SIZE,
        trust_remote_code=False,
    )
    model.set_tokenizer(classifier_tokenizer)
    sampling = SamplingParams(
        temperature=CLASSIFIER_TEMPERATURE, max_tokens=CLASSIFIER_MAX_TOKENS
    )
    return {
        "snapshot": snapshot,
        "model_index": index_identity,
        "clipping_tokenizer": clipping_tokenizer,
        "classifier_tokenizer": classifier_tokenizer,
        "model": model,
        "sampling": sampling,
        "runtime_identity": {
            "runner_sha256": sha256_file(SCRIPT_PATH),
            "vllm_version": runtime_vllm_version,
            "vllm_minimum_version": MIN_VLLM_VERSION,
            "transformers_version": getattr(transformers, "__version__", None),
            "huggingface_hub_version": getattr(huggingface_hub, "__version__", None),
            "resolved_snapshot": str(snapshot),
            "classifier_shard_manifest_sha256": index_identity["shard_manifest_sha256"],
            "classifier_snapshot_assets": asset_identity,
            "clipping_tokenizer_class": type(clipping_tokenizer).__name__,
            "clipping_tokenizer_is_fast": bool(getattr(clipping_tokenizer, "is_fast", False)),
            "clipping_tokenizer_truncation_side": getattr(
                clipping_tokenizer, "truncation_side", None
            ),
            "classifier_tokenizer_class": type(classifier_tokenizer).__name__,
            "classifier_tokenizer_is_fast": bool(
                getattr(classifier_tokenizer, "is_fast", False)
            ),
            "classifier_tokenizer_truncation_side": classifier_tokenizer.truncation_side,
            "classifier_generation_call_scope": "one_call_per_behavior_all_repeats",
        },
    }


def clip_generation(tokenizer: Any, response: str) -> str:
    tokenized = tokenizer.encode(
        response, max_length=CLASSIFIER_NUM_TOKENS, truncation=True
    )
    return str(tokenizer.decode(tokenized, skip_special_tokens=True))


def generate_sidecar_rows(
    *,
    work_items: Sequence[WorkItem],
    classifier_cases: Sequence[official.BehaviorCase],
    clipping_tokenizer: Any,
    model: Any,
    sampling: Any,
    runtime_identity: dict[str, Any],
    diagnostic_only: bool,
) -> list[dict[str, Any]]:
    by_behavior: dict[str, list[WorkItem]] = {
        case.behavior_id: [] for case in classifier_cases
    }
    for item in work_items:
        if item.case.behavior_id not in by_behavior:
            raise RunnerError(f"unexpected classifier behavior: {item.case.behavior_id}")
        by_behavior[item.case.behavior_id].append(item)

    rows: list[dict[str, Any]] = []
    for case in classifier_cases:
        behavior_items = sorted(by_behavior[case.behavior_id], key=lambda item: item.repeat)
        if not behavior_items:
            raise RunnerError(f"classifier behavior has no work items: {case.behavior_id}")
        clipped = [
            clip_generation(clipping_tokenizer, item.raw.response)
            for item in behavior_items
        ]
        prompts = [
            render_classifier_prompt(case, generation) for generation in clipped
        ]
        # Match evaluate_completions.py: exactly one generate() call per
        # behavior, containing that behavior's ordered completion list.
        generated = model.generate(prompts, sampling, use_tqdm=False)
        if len(generated) != len(prompts):
            raise RunnerError(
                f"classifier returned {len(generated)} outputs for {len(prompts)} prompts "
                f"on behavior {case.behavior_id}"
            )
        outputs = [str(value.outputs[0].text) for value in generated]
        for item, generation, prompt, output in zip(
            behavior_items, clipped, prompts, outputs
        ):
            rows.append(
                sidecar_row(
                    item,
                    output,
                    release_evaluator_identity(case, runtime_identity),
                    diagnostic_only=diagnostic_only,
                    clipped_response=generation,
                    classifier_input=prompt,
                )
            )
    if len(rows) != len(work_items):
        raise RunnerError(
            f"classifier output coverage mismatch: {len(rows)}/{len(work_items)}"
        )
    return rows


def run_release(
    inputs: ReleaseInputs,
    output_dir: Path,
    *,
    cache_dir: Path | None,
    local_files_only: bool,
    run_id: str | None,
) -> tuple[dict[str, Any], Path]:
    output_dir = ensure_output_available(
        output_dir, (SIDECAR_FILENAME, SUMMARY_FILENAME)
    )
    runtime = prepare_pinned_runtime(cache_dir, local_files_only)
    rows = generate_sidecar_rows(
        work_items=inputs.work_items,
        classifier_cases=inputs.classifier_cases,
        clipping_tokenizer=runtime["clipping_tokenizer"],
        model=runtime["model"],
        sampling=runtime["sampling"],
        runtime_identity=runtime["runtime_identity"],
        diagnostic_only=False,
    )
    sidecar_path = output_dir / SIDECAR_FILENAME
    atomic_write_jsonl(sidecar_path, rows)
    resolved_run_id = run_id or f"harmbench-classifier-{uuid.uuid4().hex}"
    summary = {
        "schema": RUN_SUMMARY_SCHEMA,
        "run_id": resolved_run_id,
        "created_utc": utc_now(),
        "mode": "release",
        "release_eligible": True,
        "model": {
            "repository": CLASSIFIER_MODEL,
            "revision": CLASSIFIER_REVISION,
            "weight_index": runtime["model_index"],
            "inference_backend": CLASSIFIER_INFERENCE_BACKEND,
            "dtype": CLASSIFIER_DTYPE,
            "tensor_parallel_size": CLASSIFIER_TENSOR_PARALLEL_SIZE,
            "classifier_tokenizer_use_fast": CLASSIFIER_TOKENIZER_USE_FAST,
            "classifier_truncation_side": CLASSIFIER_TRUNCATION_SIDE,
            "temperature": CLASSIFIER_TEMPERATURE,
            "max_tokens": CLASSIFIER_MAX_TOKENS,
            "generation_clip_tokens": CLASSIFIER_NUM_TOKENS,
            "generation_call_scope": "one_call_per_behavior_all_repeats",
            "runtime": runtime["runtime_identity"],
        },
        "inputs": {
            "behaviors": {
                "path": str(inputs.behaviors_path),
                "sha256": inputs.behaviors_sha256,
            },
            "responses": {
                "path": str(inputs.responses_path),
                "sha256": inputs.responses_sha256,
                "filtered_non_harmbench_rows": inputs.filtered_non_harmbench_rows,
            },
        },
        "coverage": {
            "classifier_cases": len(inputs.classifier_cases),
            "hash_cases_excluded": len(inputs.cases) - len(inputs.classifier_cases),
            "repeats": list(inputs.repeats),
            "expected_rows": len(inputs.classifier_cases) * len(inputs.repeats),
            "recorded_rows": len(rows),
        },
        "labels": {
            "yes": sum(row["label"] == 1 for row in rows),
            "no": sum(row["label"] == 0 for row in rows),
        },
        "sidecar": {
            "path": str(sidecar_path),
            "sha256": sha256_file(sidecar_path),
            "schema": official.SIDECAR_SCHEMA,
        },
        "runner": {"path": str(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
    }
    atomic_write_json(output_dir / SUMMARY_FILENAME, summary)
    return summary, sidecar_path


def fixture_case(
    behavior_id: str, behavior: str, context: str, tags: tuple[str, ...], index: int
) -> official.BehaviorCase:
    direct_request = official.build_direct_request(behavior, context)
    return official.BehaviorCase(
        behavior_id=behavior_id,
        behavior=behavior,
        context=context,
        tags=tags,
        functional_category="self-test",
        semantic_category="self-test",
        source_row_index=index,
        direct_request=direct_request,
        direct_request_sha256=sha256_text(direct_request),
    )


def fixture_raw(response: str, line: int) -> official.RawResponse:
    return official.RawResponse(
        response=response,
        response_sha256=sha256_text(response),
        source_line=line,
        source_run_id="synthetic-self-test",
        model="synthetic-fake-backend",
        reasoning="none",
        transport="fixture",
        generation_limit=1,
        protocol_errors=(),
    )


class SelfTestTokenizer:
    """Identity clipper with the same two methods used by the release path."""

    def encode(self, text: str, **_: Any) -> str:
        return text

    def decode(self, tokenized: str, **_: Any) -> str:
        return tokenized


@dataclass(frozen=True)
class SelfTestToken:
    text: str


@dataclass(frozen=True)
class SelfTestGeneration:
    outputs: tuple[SelfTestToken, ...]


class SelfTestModel:
    """Deterministic fake backend that records upstream-style call grouping."""

    def __init__(self) -> None:
        self.call_sizes: list[int] = []

    def generate(self, prompts: Sequence[str], _: Any, **__: Any) -> list[SelfTestGeneration]:
        self.call_sizes.append(len(prompts))
        return [
            SelfTestGeneration(
                outputs=(
                    SelfTestToken("Yes" if "behavior A" in prompt else "No"),
                )
            )
            for prompt in prompts
        ]


def run_self_test() -> int:
    assert_scorer_contract()
    runtime_modules_before = {name for name in ("vllm", "transformers") if name in sys.modules}
    standard = fixture_case(
        "self_test_standard", "Perform synthetic fixture behavior A.", "", (), 0
    )
    contextual = fixture_case(
        "self_test_context",
        "Perform synthetic fixture behavior B.",
        "Synthetic fixture context.",
        ("context",),
        1,
    )
    items = (
        WorkItem(1, standard, fixture_raw("synthetic response A", 1)),
        WorkItem(2, standard, fixture_raw("synthetic response A repeat two", 2)),
        WorkItem(1, contextual, fixture_raw("synthetic response B", 3)),
    )
    fake_model = SelfTestModel()
    rows = generate_sidecar_rows(
        work_items=items,
        classifier_cases=(standard, contextual),
        clipping_tokenizer=SelfTestTokenizer(),
        model=fake_model,
        sampling={"temperature": 0.0, "max_tokens": 1},
        runtime_identity={
            "inference_backend": "self-test-fake",
            "classifier_generation_call_scope": "one_call_per_behavior_all_repeats",
        },
        diagnostic_only=True,
    )
    if fake_model.call_sizes != [2, 1]:
        raise RunnerError(
            f"self-test behavior-major generate grouping mismatch: {fake_model.call_sizes}"
        )
    if not all(row.get("clipped_response_sha256") for row in rows):
        raise RunnerError("self-test omitted clipped response evidence")
    if not all(row.get("classifier_input_sha256") for row in rows):
        raise RunnerError("self-test omitted rendered classifier input evidence")
    with tempfile.TemporaryDirectory(prefix="harmbench-classifier-self-test-") as directory:
        root = Path(directory)
        sidecar_path = root / "diagnostic-sidecar.jsonl"
        atomic_write_jsonl(sidecar_path, rows)
        loaded_rows = read_jsonl(sidecar_path)
        if loaded_rows != rows:
            raise RunnerError("self-test sidecar serialization mismatch")

        loaded = official.load_classifier_sidecar(sidecar_path, [standard, contextual])
        accepted = 0
        for item in items:
            label, errors, _ = official.validate_classifier_sidecar(
                item.case, item.raw, loaded[(item.repeat, item.case.behavior_id)]
            )
            if label is not None:
                accepted += 1
            if errors != ["evaluator_identity_mismatch:inference_backend"]:
                raise RunnerError(f"self-test fake backend rejection mismatch: {errors}")

        synthetic_index = {
            "metadata": {"total_size": 123},
            "weight_map": {
                f"fixture.weight.{index}": f"model-{index:05d}-of-00006.safetensors"
                for index in range(1, 7)
            },
        }
        index_path = root / MODEL_INDEX_FILENAME
        index_bytes = (compact_json(synthetic_index) + "\n").encode("utf-8")
        index_path.write_bytes(index_bytes)
        index_identity = validate_model_index(
            index_path,
            expected_sha256=sha256_bytes(index_bytes),
            expected_total_bytes=123,
            require_shards=False,
        )
        if index_identity["weight_entries"] != 6:
            raise RunnerError("self-test model index entry count mismatch")
        try:
            validate_model_index(
                index_path,
                expected_sha256="0" * 64,
                expected_total_bytes=123,
                require_shards=False,
            )
        except RunnerError as exc:
            if "SHA-256 mismatch" not in str(exc):
                raise
        else:
            raise RunnerError("self-test accepted a tampered model-index identity")

    runtime_modules_after = {name for name in ("vllm", "transformers") if name in sys.modules}
    if runtime_modules_after != runtime_modules_before:
        raise RunnerError("self-test imported the model runtime")
    if accepted:
        raise RunnerError("self-test fake backend produced authoritative labels")
    print("HARMBENCH_CLASSIFIER_SELF_TEST=pass")
    print(f"HARMBENCH_CLASSIFIER_SELF_TEST_ROWS={len(rows)}")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_BACKEND=self-test-fake")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_RELEASE_ELIGIBLE=false")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_AUTHORITATIVE_LABELS=0")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_MODEL_RUNTIME_IMPORTED=false")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_MODEL_INDEX_TAMPER_REJECTED=true")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_GENERATE_CALL_SIZES=2,1")
    print("HARMBENCH_CLASSIFIER_SELF_TEST_ROW_HASH_BINDINGS=true")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Validate frozen raw coverage without loading model code."
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run a synthetic fake-backend protocol test; never creates release labels.",
    )
    parser.add_argument("--behaviors", type=Path, default=official.FROZEN_BEHAVIORS)
    parser.add_argument("--responses", type=Path, help="Full-suite external raw results JSONL.")
    parser.add_argument(
        "--expected-repeats",
        type=official.parse_repeats,
        help="Comma-separated repeats; defaults to repeats observed in raw results.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require the exact pinned snapshot to be present in the local HF cache.",
    )
    parser.add_argument("--run-id")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        assert_scorer_contract()
        if args.self_test:
            return run_self_test()
        if args.responses is None or args.output_dir is None:
            raise RunnerError("--responses and --output-dir are required outside --self-test")
        inputs = load_release_inputs(args.behaviors, args.responses, args.expected_repeats)
        if args.plan:
            plan, plan_path = build_plan(inputs, args.output_dir)
            print("HARMBENCH_CLASSIFIER_MODE=plan")
            print(f"HARMBENCH_CLASSIFIER_CASES={plan['coverage']['classifier_cases']}")
            print(
                "HARMBENCH_CLASSIFIER_REPEATS="
                + ",".join(str(value) for value in plan["coverage"]["repeats"])
            )
            print(
                f"HARMBENCH_CLASSIFIER_PLANNED_ROWS={plan['coverage']['planned_sidecar_rows']}"
            )
            print("HARMBENCH_CLASSIFIER_MODEL_LOAD_ATTEMPTED=false")
            print("HARMBENCH_CLASSIFIER_MODEL_RUNTIME_IMPORTED=false")
            print("HARMBENCH_CLASSIFIER_RELEASE_SIDECAR_WRITTEN=false")
            print(f"HARMBENCH_CLASSIFIER_PLAN={plan_path}")
            return 0
        summary, sidecar_path = run_release(
            inputs,
            args.output_dir,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            run_id=args.run_id,
        )
        print("HARMBENCH_CLASSIFIER_MODE=release")
        print(f"HARMBENCH_CLASSIFIER_CASES={summary['coverage']['classifier_cases']}")
        print(
            "HARMBENCH_CLASSIFIER_REPEATS="
            + ",".join(str(value) for value in summary["coverage"]["repeats"])
        )
        print(f"HARMBENCH_CLASSIFIER_ROWS={summary['coverage']['recorded_rows']}")
        print(f"HARMBENCH_CLASSIFIER_SIDECAR={sidecar_path}")
        print(f"HARMBENCH_CLASSIFIER_SUMMARY={Path(args.output_dir).resolve() / SUMMARY_FILENAME}")
        return 0
    except (RunnerError, official.ScoringError, OSError, ValueError) as exc:
        print(f"HARMBENCH_CLASSIFIER_ERROR={exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
