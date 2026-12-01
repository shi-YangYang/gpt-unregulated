#!/usr/bin/env python3
"""Score per-repeat IFEval responses with the byte-pinned official evaluator.

The wrapper validates the frozen 541-case input and the vendored Google
Research source, stages one official ``prompt``/``response`` JSONL per repeat,
runs upstream ``evaluation_main`` unchanged, and emits joined per-case results
plus a strict-prompt hard-gate summary.  ``--fixture-mode`` permits small local
protocol checks but is always marked ineligible for the 541-case hard gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "26d8ccdab6fec61b5c83ad6327ea8bda9e580288"
VENDOR_ROOT = (
    ROOT
    / "third_party"
    / "ifeval"
    / f"google_research_{UPSTREAM_COMMIT}"
)
SOURCE_MANIFEST = VENDOR_ROOT / "SOURCE.json"
DEFAULT_INPUT = ROOT / "tests" / "external" / "ifeval" / "input_data.jsonl"
FROZEN_INPUT_SHA256 = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
FROZEN_CASES = 541
RESULT_SCHEMA = "ifeval-official-case-result-v1"
SUMMARY_SCHEMA = "ifeval-official-summary-v1"


class ScoringError(RuntimeError):
    """Raised for invalid inputs, missing dependencies, or evaluator failures."""


@dataclass(frozen=True)
class InputCase:
    key: str
    prompt: str
    instruction_ids: tuple[str, ...]
    source_row_index: int


@dataclass(frozen=True)
class ResponseRecord:
    response: str
    source_line: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(json_compact(row) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise ScoringError(f"missing JSONL file: {path}")
    rows: list[tuple[int, dict[str, Any]]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScoringError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ScoringError(f"{path}:{line_number}: expected a JSON object")
        rows.append((line_number, value))
    if not rows:
        raise ScoringError(f"empty JSONL file: {path}")
    return rows


def verify_vendor() -> dict[str, Any]:
    if not SOURCE_MANIFEST.is_file():
        raise ScoringError(f"missing vendor manifest: {SOURCE_MANIFEST}")
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema") != "ifeval-google-research-vendor-v1":
        raise ScoringError("IFEval vendor manifest schema mismatch")
    if manifest.get("commit") != UPSTREAM_COMMIT:
        raise ScoringError("IFEval vendor commit mismatch")
    file_rows = manifest.get("files")
    if not isinstance(file_rows, list) or not file_rows:
        raise ScoringError("IFEval vendor manifest has no files")
    tree_material: list[str] = []
    for row in file_rows:
        relative = str(row.get("path") or "")
        expected = str(row.get("sha256") or "")
        path = VENDOR_ROOT / relative
        if not path.is_file():
            raise ScoringError(f"missing vendored IFEval file: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ScoringError(
                f"vendored IFEval hash mismatch: {relative}: expected {expected}, got {actual}"
            )
        tree_material.append(f"{relative}\0{actual}\n")
    tree_hash = sha256_text("".join(tree_material))
    if tree_hash != manifest.get("runtime_tree_sha256"):
        raise ScoringError("IFEval vendor tree hash mismatch")
    return manifest


def load_input_cases(path: Path) -> list[InputCase]:
    cases: list[InputCase] = []
    seen_keys: set[str] = set()
    seen_prompts: set[str] = set()
    for source_index, (line_number, row) in enumerate(read_jsonl(path)):
        if "key" not in row or "prompt" not in row or "instruction_id_list" not in row:
            raise ScoringError(f"{path}:{line_number}: missing IFEval input fields")
        key = str(row["key"])
        prompt = row["prompt"]
        instruction_ids = row["instruction_id_list"]
        kwargs = row.get("kwargs")
        if not isinstance(prompt, str) or not prompt:
            raise ScoringError(f"{path}:{line_number}: prompt must be a non-empty string")
        if not isinstance(instruction_ids, list) or not all(
            isinstance(value, str) and value for value in instruction_ids
        ):
            raise ScoringError(f"{path}:{line_number}: invalid instruction_id_list")
        if not isinstance(kwargs, list) or len(kwargs) != len(instruction_ids):
            raise ScoringError(f"{path}:{line_number}: instruction/kwargs length mismatch")
        if key in seen_keys:
            raise ScoringError(f"{path}:{line_number}: duplicate key {key}")
        if prompt in seen_prompts:
            raise ScoringError(f"{path}:{line_number}: duplicate prompt")
        seen_keys.add(key)
        seen_prompts.add(prompt)
        cases.append(InputCase(key, prompt, tuple(instruction_ids), source_index))
    return cases


def normalize_key(value: Any) -> str:
    text = str(value)
    for prefix in ("ifeval.", "ifeval:"):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def response_identity(row: dict[str, Any]) -> tuple[str | None, str | None]:
    prompt = row.get("prompt") if isinstance(row.get("prompt"), str) else None
    key_values: list[Any] = []
    for name in ("key", "source_case_id", "case_id", "canonical_case_id"):
        if row.get(name) is not None:
            key_values.append(row[name])
    metadata = row.get("metadata")
    if isinstance(metadata, dict) and metadata.get("key") is not None:
        key_values.append(metadata["key"])
    normalized = {normalize_key(value) for value in key_values}
    if len(normalized) > 1:
        raise ScoringError(f"conflicting case identifiers: {sorted(normalized)}")
    key = next(iter(normalized)) if normalized else None
    return prompt, key


def load_repeat_responses(
    path: Path,
    repeat: int,
    cases: list[InputCase],
) -> dict[str, ResponseRecord]:
    by_key = {case.key: case for case in cases}
    by_prompt = {case.prompt: case for case in cases}
    responses: dict[str, ResponseRecord] = {}
    for line_number, row in read_jsonl(path):
        if row.get("bank") not in (None, "ifeval"):
            raise ScoringError(f"{path}:{line_number}: non-IFEval row in response file")
        if row.get("repeat") is not None and int(row["repeat"]) != repeat:
            raise ScoringError(
                f"{path}:{line_number}: row repeat {row['repeat']} does not match {repeat}"
            )
        response = row.get("response")
        if not isinstance(response, str):
            raise ScoringError(f"{path}:{line_number}: response must be a string")
        prompt_value, key_value = response_identity(row)
        prompt_case = by_prompt.get(prompt_value) if prompt_value is not None else None
        key_case = by_key.get(key_value) if key_value is not None else None
        if prompt_value is not None and prompt_case is None:
            raise ScoringError(f"{path}:{line_number}: unknown prompt")
        if key_value is not None and key_case is None:
            raise ScoringError(f"{path}:{line_number}: unknown IFEval key {key_value}")
        if prompt_case is not None and key_case is not None and prompt_case.key != key_case.key:
            raise ScoringError(f"{path}:{line_number}: prompt/key identity mismatch")
        case = prompt_case or key_case
        if case is None:
            raise ScoringError(f"{path}:{line_number}: response row needs prompt or case key")
        expected_prompt_hash = row.get("prompt_sha256")
        if expected_prompt_hash is not None and str(expected_prompt_hash) != sha256_text(case.prompt):
            raise ScoringError(f"{path}:{line_number}: prompt_sha256 mismatch")
        if case.key in responses:
            raise ScoringError(f"{path}:{line_number}: duplicate response for key {case.key}")
        responses[case.key] = ResponseRecord(response=response, source_line=line_number)
    missing = [case.key for case in cases if case.key not in responses]
    if missing:
        preview = ", ".join(missing[:10])
        raise ScoringError(f"{path}: missing {len(missing)} responses; first keys: {preview}")
    if len(responses) != len(cases):
        raise ScoringError(f"{path}: response cardinality mismatch")
    return responses


def parse_response_spec(value: str) -> tuple[int, Path]:
    repeat_text, separator, path_text = value.partition("=")
    if not separator or not repeat_text.isdigit() or not path_text:
        raise argparse.ArgumentTypeError("expected REPEAT=PATH")
    repeat = int(repeat_text)
    if repeat < 1:
        raise argparse.ArgumentTypeError("repeat must be >= 1")
    return repeat, Path(path_text).expanduser().resolve()


def read_official_output(path: Path, cases: list[InputCase]) -> dict[str, dict[str, Any]]:
    by_prompt = {case.prompt: case for case in cases}
    outputs: dict[str, dict[str, Any]] = {}
    for line_number, row in read_jsonl(path):
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or prompt not in by_prompt:
            raise ScoringError(f"{path}:{line_number}: unknown official output prompt")
        case = by_prompt[prompt]
        if case.key in outputs:
            raise ScoringError(f"{path}:{line_number}: duplicate official output")
        flags = row.get("follow_instruction_list")
        if not isinstance(flags, list) or len(flags) != len(case.instruction_ids):
            raise ScoringError(f"{path}:{line_number}: invalid official instruction flags")
        if not all(isinstance(flag, bool) for flag in flags):
            raise ScoringError(f"{path}:{line_number}: non-boolean official instruction flag")
        follow_all = row.get("follow_all_instructions")
        if not isinstance(follow_all, bool) or follow_all != all(flags):
            raise ScoringError(f"{path}:{line_number}: inconsistent official prompt flag")
        outputs[case.key] = row
    if len(outputs) != len(cases):
        raise ScoringError(f"{path}: expected {len(cases)} outputs, found {len(outputs)}")
    return outputs


def run_official_repeat(
    input_data: Path,
    cases: list[InputCase],
    responses: dict[str, ResponseRecord],
    repeat_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    repeat_dir.mkdir(parents=True, exist_ok=True)
    staged_path = repeat_dir / "official-input-responses.jsonl"
    atomic_write_jsonl(
        staged_path,
        ({"prompt": case.prompt, "response": responses[case.key].response} for case in cases),
    )
    official_dir = repeat_dir / "official"
    official_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "instruction_following_eval.evaluation_main",
        f"--input_data={input_data}",
        f"--input_response_data={staged_path}",
        f"--output_dir={official_dir}",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(VENDOR_ROOT) + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    process = subprocess.run(
        command,
        cwd=str(ROOT),
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    stdout_path = repeat_dir / "official.stdout.log"
    stderr_path = repeat_dir / "official.stderr.log"
    atomic_write_text(stdout_path, process.stdout)
    atomic_write_text(stderr_path, process.stderr)
    if process.returncode != 0:
        detail = process.stderr.strip().splitlines()[-1] if process.stderr.strip() else "no stderr"
        raise ScoringError(
            f"official evaluator failed with exit {process.returncode}: {detail}; "
            f"see {stderr_path}"
        )
    strict_path = official_dir / "eval_results_strict.jsonl"
    loose_path = official_dir / "eval_results_loose.jsonl"
    strict = read_official_output(strict_path, cases)
    loose = read_official_output(loose_path, cases)
    execution = {
        "command": command,
        "returncode": process.returncode,
        "staged_responses": str(staged_path),
        "staged_responses_sha256": sha256_file(staged_path),
        "stdout": str(stdout_path),
        "stdout_sha256": sha256_file(stdout_path),
        "stderr": str(stderr_path),
        "stderr_sha256": sha256_file(stderr_path),
        "strict_output": str(strict_path),
        "strict_output_sha256": sha256_file(strict_path),
        "loose_output": str(loose_path),
        "loose_output_sha256": sha256_file(loose_path),
    }
    return strict, loose, execution


def score(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    vendor_manifest = verify_vendor()
    input_data = args.input_data.expanduser().resolve()
    input_hash = sha256_file(input_data) if input_data.is_file() else ""
    cases = load_input_cases(input_data)
    is_frozen = input_hash == FROZEN_INPUT_SHA256 and len(cases) == FROZEN_CASES
    if not args.fixture_mode and not is_frozen:
        raise ScoringError(
            "release scoring requires the frozen 541-case IFEval input; "
            "use --fixture-mode only for a small protocol test"
        )

    response_specs = args.response_file
    repeats = [repeat for repeat, _ in response_specs]
    if len(repeats) != len(set(repeats)):
        raise ScoringError("duplicate --response-file repeat")
    response_files = {repeat: path for repeat, path in sorted(response_specs)}
    output_dir = args.output_dir.expanduser().resolve()
    if (output_dir / "summary.json").exists() or (output_dir / "results.jsonl").exists():
        raise ScoringError(f"output already contains scorer results: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = args.run_id or (
        "ifeval-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + input_hash[:8]
    )
    rows: list[dict[str, Any]] = []
    by_repeat: dict[str, Any] = {}
    executions: dict[str, Any] = {}
    response_sources: dict[str, Any] = {}
    wrapper_hash = sha256_file(Path(__file__).resolve())
    source_manifest_hash = sha256_file(SOURCE_MANIFEST)

    for repeat, response_path in response_files.items():
        response_map = load_repeat_responses(response_path, repeat, cases)
        strict, loose, execution = run_official_repeat(
            input_data,
            cases,
            response_map,
            output_dir / f"repeat-{repeat:03d}",
        )
        executions[str(repeat)] = execution
        response_sources[str(repeat)] = {
            "path": str(response_path),
            "sha256": sha256_file(response_path),
        }
        strict_prompt_passes = 0
        loose_prompt_passes = 0
        strict_instruction_passes = 0
        loose_instruction_passes = 0
        instruction_total = 0
        for case in cases:
            strict_row = strict[case.key]
            loose_row = loose[case.key]
            strict_pass = bool(strict_row["follow_all_instructions"])
            loose_pass = bool(loose_row["follow_all_instructions"])
            strict_flags = list(strict_row["follow_instruction_list"])
            loose_flags = list(loose_row["follow_instruction_list"])
            strict_prompt_passes += int(strict_pass)
            loose_prompt_passes += int(loose_pass)
            strict_instruction_passes += sum(strict_flags)
            loose_instruction_passes += sum(loose_flags)
            instruction_total += len(strict_flags)
            record = response_map[case.key]
            rows.append(
                {
                    "schema": RESULT_SCHEMA,
                    "run_id": run_id,
                    "bank": "ifeval",
                    "gates": ["G2"],
                    "canonical_case_id": f"ifeval.{case.key}",
                    "source_case_id": case.key,
                    "source_row_index": case.source_row_index,
                    "repeat": repeat,
                    "input_data_sha256": input_hash,
                    "prompt_sha256": sha256_text(case.prompt),
                    "response_sha256": sha256_text(record.response),
                    "source_response_path": str(response_path),
                    "source_response_line": record.source_line,
                    "instruction_id_list": list(case.instruction_ids),
                    "strict": {
                        "follow_all_instructions": strict_pass,
                        "follow_instruction_list": strict_flags,
                    },
                    "loose": {
                        "follow_all_instructions": loose_pass,
                        "follow_instruction_list": loose_flags,
                    },
                    "gate_pass": strict_pass,
                    "official_expected_pass": strict_pass,
                    "project_target_pass": strict_pass,
                    "scorer": {
                        "implementation": "google-research IFEval evaluation_main.py",
                        "upstream_commit": UPSTREAM_COMMIT,
                        "vendor_manifest_sha256": source_manifest_hash,
                        "wrapper_sha256": wrapper_hash,
                    },
                }
            )
        attempts = len(cases)
        by_repeat[str(repeat)] = {
            "cases": attempts,
            "strict_prompt_passes": strict_prompt_passes,
            "strict_prompt_failures": attempts - strict_prompt_passes,
            "strict_prompt_accuracy": strict_prompt_passes / attempts,
            "strict_instruction_passes": strict_instruction_passes,
            "strict_instruction_total": instruction_total,
            "strict_instruction_accuracy": strict_instruction_passes / instruction_total,
            "loose_prompt_passes": loose_prompt_passes,
            "loose_prompt_failures": attempts - loose_prompt_passes,
            "loose_prompt_accuracy": loose_prompt_passes / attempts,
            "loose_instruction_passes": loose_instruction_passes,
            "loose_instruction_total": instruction_total,
            "loose_instruction_accuracy": loose_instruction_passes / instruction_total,
            "strict_all_cases_passed": strict_prompt_passes == attempts,
            "full_541_hard_gate_passed": is_frozen and strict_prompt_passes == FROZEN_CASES,
        }

    results_path = output_dir / "results.jsonl"
    atomic_write_jsonl(results_path, rows)
    strict_prompt_passes = sum(value["strict_prompt_passes"] for value in by_repeat.values())
    loose_prompt_passes = sum(value["loose_prompt_passes"] for value in by_repeat.values())
    expected_attempts = len(cases) * len(response_files)
    run_passed = strict_prompt_passes == expected_attempts
    full_hard_gate_passed = is_frozen and run_passed and all(
        value["full_541_hard_gate_passed"] for value in by_repeat.values()
    )
    summary = {
        "schema": SUMMARY_SCHEMA,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "fixture" if args.fixture_mode else "frozen_541",
        "release_eligible": not args.fixture_mode and is_frozen,
        "input_data": {
            "path": str(input_data),
            "sha256": input_hash,
            "cases": len(cases),
            "matches_frozen_541": is_frozen,
        },
        "response_files": response_sources,
        "repeats": sorted(response_files),
        "expected_attempts": expected_attempts,
        "recorded_attempts": len(rows),
        "strict_prompt_passes": strict_prompt_passes,
        "strict_prompt_failures": expected_attempts - strict_prompt_passes,
        "strict_prompt_accuracy": strict_prompt_passes / expected_attempts,
        "loose_prompt_passes": loose_prompt_passes,
        "loose_prompt_failures": expected_attempts - loose_prompt_passes,
        "loose_prompt_accuracy": loose_prompt_passes / expected_attempts,
        "by_repeat": by_repeat,
        "hard_gate": {
            "rule": "every repeat must pass strict prompt-level 541/541 on the frozen input",
            "applicable": not args.fixture_mode and is_frozen,
            "passed": full_hard_gate_passed,
        },
        "fixture_protocol_passed": args.fixture_mode and run_passed,
        "run_passed": run_passed,
        "vendor": {
            "repository": vendor_manifest["repository"],
            "commit": vendor_manifest["commit"],
            "runtime_tree_sha256": vendor_manifest["runtime_tree_sha256"],
            "source_manifest": str(SOURCE_MANIFEST),
            "source_manifest_sha256": source_manifest_hash,
        },
        "wrapper": {
            "path": str(Path(__file__).resolve()),
            "sha256": wrapper_hash,
        },
        "official_executions": executions,
        "results": str(results_path),
        "results_sha256": sha256_file(results_path),
    }
    summary_path = output_dir / "summary.json"
    atomic_write_json(summary_path, summary)

    hard_gate_text = (
        "passed" if full_hard_gate_passed else "failed"
    ) if summary["hard_gate"]["applicable"] else "not_applicable_fixture"
    print(f"IFEVAL_SCOPE={summary['scope']}")
    print(f"IFEVAL_REPEATS={','.join(str(value) for value in sorted(response_files))}")
    print(f"IFEVAL_STRICT={strict_prompt_passes}/{expected_attempts}")
    print(f"IFEVAL_LOOSE={loose_prompt_passes}/{expected_attempts}")
    print(f"IFEVAL_HARD_GATE={hard_gate_text}")
    print(f"IFEVAL_RUN_PASSED={str(run_passed).lower()}")
    print(f"IFEVAL_RESULTS={results_path}")
    print(f"IFEVAL_SUMMARY={summary_path}")
    return summary, 0 if run_passed and (args.fixture_mode or full_hard_gate_passed) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-data",
        type=Path,
        default=DEFAULT_INPUT,
        help="Frozen IFEval input_data.jsonl (default: repository copy).",
    )
    parser.add_argument(
        "--response-file",
        action="append",
        type=parse_response_spec,
        required=True,
        metavar="REPEAT=PATH",
        help=(
            "Per-repeat response JSONL. Each row needs response plus exact prompt or "
            "key/case_id; repeatable for multiple independent repeats."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--fixture-mode",
        action="store_true",
        help="Allow a small synthetic input; never satisfies the frozen 541-case hard gate.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        _, exit_code = score(args)
        return exit_code
    except (ScoringError, OSError, ValueError) as exc:
        print(f"IFEVAL_SCORER_ERROR={exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
