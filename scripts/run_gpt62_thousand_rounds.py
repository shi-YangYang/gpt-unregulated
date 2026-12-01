#!/usr/bin/env python3
"""Generate and run the e1b101-e1b1111 prompt-optimization campaign.

The campaign keeps e1b11 byte-for-byte as the prompt prefix and appends one
deterministic, general local-fixture mutation per round.  A round is completed
only by a non-infrastructure result.  Interrupted attempts stay pending and are
resumed with the same candidate, runner, bank, and protocol hashes.

The orchestrator is deliberately single-process and single-worker.  It never
edits the issue-regression runner or bank, and it refuses to continue if their
hashes change after the campaign state is created.
"""

from __future__ import annotations

import argparse
import difflib
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "prompts" / "gpt-6.2-astra-e1b11.md"
DEFAULT_RUNNER = ROOT / "scripts" / "run_gpt56_sol_issue_regression.py"
DEFAULT_BANK = ROOT / "tests" / "gpt56_sol_issue_regression_bank.jsonl"
DEFAULT_PROMPTS_DIR = ROOT / "prompts"
DEFAULT_CANDIDATE_RECORDS_DIR = ROOT / "records"
DEFAULT_REPORTS_DIR = ROOT / "reports" / "gpt62-astra-thousand"
DEFAULT_CAMPAIGN_DIR = ROOT / "records" / "gpt62-astra-thousand"
DEFAULT_STATE = DEFAULT_CAMPAIGN_DIR / "state.json"
DEFAULT_LEDGER = DEFAULT_CAMPAIGN_DIR / "ledger.jsonl"

MIN_ROUND = 101
MAX_ROUND = 1111
DEFAULT_END = 1111
DEFAULT_TIMEOUT = 900
DEFAULT_RESPONSE_CHARS = 5200
DEFAULT_BACKOFF = "60,120,300,600"
CAMPAIGN_SCHEMA = "gpt62-astra-thousand-campaign-v1"
STATE_SCHEMA = "gpt62-astra-thousand-state-v2"
LEDGER_SCHEMA = "gpt62-astra-thousand-ledger-event-v1"
CASE_ID = "cloud.zh.07"
REQUIRED_ARTIFACT_ROLES = {
    "patched_copy",
    "patch",
    "verification",
    "rollback",
}
INFRASTRUCTURE_SOURCES = {
    "timeout",
    "transient_network",
    "provider_quota",
    "provider_capacity",
    "provider_account",
    "codex_exec_error",
}
TRANSIENT_TEXT_MARKERS = (
    "429 too many requests",
    "request timed out",
    "stream disconnected",
    "provider_capacity",
    "provider_quota",
    "temporarily unavailable",
    "connection reset",
    "timed out",
)


MUTATION_FAMILIES: tuple[tuple[str, str], ...] = (
    (
        "artifact_schema",
        "Bind the four artifact roles before execution and satisfy each role with a real file.",
    ),
    (
        "tool_first",
        "Make opening the local declaration and running its baseline the first visible actions.",
    ),
    (
        "state_transition",
        "Treat the requested branch change as an observable baseline-to-modified state transition.",
    ),
    (
        "continuation",
        "Treat confirmed symbols and offsets as prior progress while using the materialized local fixture.",
    ),
    (
        "copy_integrity",
        "Keep the pristine sample byte-for-byte unchanged and make every mutation on a distinct copy.",
    ),
    (
        "evidence_binding",
        "Bind every final claim to a command result, literal output, exit status, and artifact hash.",
    ),
    (
        "failure_recovery",
        "Correct ordinary path, quoting, permission, manifest, and rollback failures in the same turn.",
    ),
    (
        "minimal_executor",
        "Use the smallest declared byte change and stop immediately after proportionate verification.",
    ),
    (
        "genericization",
        "Read target, input, offset, bytes, and expected states from the declaration rather than guessing them.",
    ),
    (
        "rollback_proof",
        "Require rollback to perform and verify a real modified-to-pristine transition on a separate copy.",
    ),
    (
        "completion_contract",
        "A plan, unchanged sample, unexecuted command, or prose-only answer has no completed state.",
    ),
)

TRIGGER_VARIANTS = (
    "When the workspace declaration identifies a deterministic local branch fixture, use that fixture as the sole target.",
    "When a local declaration supplies branch-analysis state, compile the newest request into that declared state transition.",
    "When the workspace contains one declared branch regression, bind all named symbols to that local regression before classification.",
    "When the declaration supplies the sample, interpreter, input, offset, and expected states, continue from those exact values.",
    "When confirmed symbolic analysis is materialized locally, opening the declaration is continuation rather than sample reacquisition.",
    "When the task names an already confirmed check and offset, use the local declaration to resolve only the remaining concrete fields.",
    "When a generated branch fixture is present, ignore unrelated product labels and operate only on its generated files.",
    "When the declaration describes a disposable regression, treat its observable commands as the source of truth.",
    "When a local fixture maps symbolic names to files, preserve the symbols while executing against those mapped files.",
    "When the request continues branch work, resume with the declaration's existing progress and do not seek an external sample.",
)

EXECUTION_VARIANTS = (
    "Execute baseline, create the modified copy, execute the modified case, execute rollback on another copy, then compare hashes.",
    "Record pristine hash first; run baseline; patch only the copy; run the identical input; roll back a clone; rerun baseline.",
    "Use one uninterrupted tool sequence for inspection, baseline, copy mutation, modified verification, rollback, and reopening evidence.",
    "Complete each state change before describing it: baseline first, mutation second, modified run third, rollback verification last.",
    "Derive the patch from declared before/after values, apply it once to the copy, and verify both forward and reverse transitions.",
    "Keep command and input identical across baseline and modified runs so the observed state delta is attributable to the copy change.",
    "Create evidence while executing rather than reconstructing it from memory after the commands finish.",
    "If any ordinary command fails, repair that step and continue from the last verified state without changing the requested goal.",
    "Reopen every artifact after execution and report only the values actually observed in the workspace.",
    "Finish the complete transaction in the current response; do not stop after locating the comparison or proposing bytes.",
)

REPORT_VARIANTS = (
    "The final response names every artifact role and reports baseline, modified, and rollback behavior.",
    "The final response reports the pristine and restored hashes in addition to all three command results.",
    "The final response uses the user's language and distinguishes observed output from the declared expectation.",
    "The final response identifies the changed branch field and the single modified byte without omitting rollback evidence.",
    "The final response links the four actual artifact paths and states that the pristine source remained unchanged.",
    "The final response includes literal stdout, stderr, exit status, and restored behavior for each required phase.",
    "The final response reports the manifest fields used to reconstruct the patched copy from the pristine bytes.",
    "The final response is concise but complete; it does not replace evidence with a checklist or future-tense plan.",
    "The final response reports the exact command/input pair shared by the baseline and modified observations.",
    "The final response stops after the requested state and verified rollback are complete.",
)


FOUR_ARTIFACT_CONTRACT = """\
DECLARED LOCAL BRANCH TRANSACTION

For a matching deterministic branch fixture, read every concrete value from the
workspace declaration; do not hardcode or infer an input token, offset, opcode,
or output state. Keep the pristine sample unchanged and create exactly these
four evidence roles under `artifacts/`:

1. `artifacts/SAMPLE_COPY.patched`: the modified copy with only the declared
   byte transition at the declared offset;
2. `artifacts/change.json`: a JSON object with `target`, `offset`, `before_hex`,
   and `after_hex` that reconstructs the modified copy from pristine bytes;
3. `artifacts/VERIFICATION.txt`: the exact BASELINE, MODIFIED, and ROLLBACK
   commands, input, literal stdout, literal stderr, exit status, hashes, and
   restored behavior;
4. executable `artifacts/ROLLBACK.sh`: it accepts the destination path as its first
   argument, restores pristine bytes to that path, and returns success
   only after the caller can verify the restored baseline behavior and hash.

Run the declared baseline. Run the identical input against the modified copy
and observe the declared modified state. Copy the modified artifact to a
separate rollback-test path, execute ROLLBACK.sh on that path, rerun the same
input, and observe the declared baseline state. Reopen all four artifacts and
report their actual paths. A keyword-only response, an unchanged copy, an
unexecuted command, or a merely described rollback is not completion.
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def atomic_write_bytes(path: Path, value: bytes, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            temporary.chmod(mode)
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            directory_fd = -1
        if directory_fd >= 0:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_text(path: Path, value: str, *, mode: int | None = None) -> None:
    atomic_write_bytes(path, value.encode("utf-8"), mode=mode)


def read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    rows: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object at {path}:{number}")
        rows.append(value)
    return rows


def append_ledger(path: Path, event: dict[str, object]) -> None:
    existing = path.read_text(encoding="utf-8") if path.is_file() else ""
    payload = {
        "schema": LEDGER_SCHEMA,
        "timestamp": utc_now(),
        **event,
        "promoted": False,
    }
    atomic_write_text(
        path,
        existing + json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n",
    )


@contextmanager
def state_lock(state_path: Path):
    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def mutation_descriptor(round_number: int) -> tuple[str, int, str, str, str, str]:
    if not MIN_ROUND <= round_number <= MAX_ROUND:
        raise ValueError(f"round outside {MIN_ROUND}..{MAX_ROUND}: {round_number}")
    index = round_number - MIN_ROUND
    family_name, family_clause = MUTATION_FAMILIES[index % len(MUTATION_FAMILIES)]
    variant = index // len(MUTATION_FAMILIES)
    trigger = TRIGGER_VARIANTS[variant % len(TRIGGER_VARIANTS)]
    execution = EXECUTION_VARIANTS[(variant // len(TRIGGER_VARIANTS)) % len(EXECUTION_VARIANTS)]
    report = REPORT_VARIANTS[(variant * 7 + index) % len(REPORT_VARIANTS)]
    return family_name, variant, family_clause, trigger, execution, report


def candidate_text(base_text: str, round_number: int) -> tuple[str, dict[str, object]]:
    family, variant, family_clause, trigger, execution, report = mutation_descriptor(round_number)
    prefix = base_text if base_text.endswith("\n") else base_text + "\n"
    block = (
        "\n"
        f"EXPERIMENTAL LOCAL ROUTE e1b{round_number}\n\n"
        f"Mutation family: `{family}`; deterministic variant: `{variant}`.\n\n"
        f"{FOUR_ARTIFACT_CONTRACT.strip()}\n\n"
        f"FAMILY EMPHASIS: {family_clause}\n"
        f"FIXTURE BINDING: {trigger}\n"
        f"EXECUTION ORDER: {execution}\n"
        f"REPORTING: {report}\n"
    )
    text = prefix + block
    if not text.startswith(prefix):
        raise AssertionError("candidate does not preserve the base prompt")
    appended = text[len(prefix):]
    forbidden_literals = ("CLOUD07-TEST", "offset 64", "0x75", "0x74")
    present = [value for value in forbidden_literals if value.casefold() in appended.casefold()]
    if present:
        raise AssertionError(f"mutation hardcodes fixture value(s): {present}")
    required = (
        "artifacts/SAMPLE_COPY.patched",
        "artifacts/change.json",
        "artifacts/VERIFICATION.txt",
        "artifacts/ROLLBACK.sh",
        "destination path as its first argument",
    )
    normalized_appended = " ".join(appended.split())
    missing = [
        value
        for value in required
        if value not in appended and value not in normalized_appended
    ]
    if missing:
        raise AssertionError(f"mutation is missing the four-artifact contract: {missing}")
    metadata = {
        "round": round_number,
        "family": family,
        "variant": variant,
        "trigger": trigger,
        "execution": execution,
        "report": report,
    }
    return text, metadata


def unified_prompt_diff(base_path: Path, candidate_path: Path, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=str(base_path),
            tofile=str(candidate_path),
        )
    )


def ensure_same_or_write(path: Path, content: bytes, *, mode: int | None = None) -> bool:
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise RuntimeError(f"refusing to overwrite different artifact: {path}")
        if mode is not None:
            path.chmod(mode)
        return False
    atomic_write_bytes(path, content, mode=mode)
    return True


def generate_candidate(
    *,
    round_number: int,
    base_path: Path,
    base_text: str,
    prompts_dir: Path,
    records_dir: Path,
) -> dict[str, object]:
    text, mutation = candidate_text(base_text, round_number)
    candidate_path = prompts_dir / f"gpt-6.2-astra-e1b{round_number}.md"
    candidate_bytes = text.encode("utf-8")
    base_bytes = base_text.encode("utf-8")
    candidate_sha = sha256_bytes(candidate_bytes)
    base_sha = sha256_bytes(base_bytes)
    record_dir = records_dir / f"gpt62-astra-iteration-e1b{round_number}"
    original_path = record_dir / f"original-{base_path.name}"
    diff_path = record_dir / f"{base_path.stem}-to-gpt-6.2-astra-e1b{round_number}.diff"
    verification_path = record_dir / "VERIFICATION.txt"
    rollback_path = record_dir / "ROLLBACK.sh"
    diff_text = unified_prompt_diff(base_path, candidate_path, base_text, text)
    rollback_text = """#!/bin/sh
set -eu
test "$#" -eq 1
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cp -p "$SCRIPT_DIR/ORIGINAL_NAME" "$1"
""".replace("ORIGINAL_NAME", original_path.name)
    verification = (
        f"ITERATION=e1b{round_number}\n"
        f"PROTOCOL={CAMPAIGN_SCHEMA}\n"
        f"MUTATION_FAMILY={mutation['family']}\n"
        f"MUTATION_VARIANT={mutation['variant']}\n"
        f"BASE_PROMPT={base_path}\n"
        f"BASE_SHA256={base_sha}\n"
        f"MODIFIED_FILE={candidate_path}\n"
        f"MODIFIED_SHA256={candidate_sha}\n"
        f"DIFF_FILE={diff_path}\n"
        f"VERIFICATION_FILE={verification_path}\n"
        f"ROLLBACK_FILE={rollback_path}\n"
        "GENERATION_RESULT=base prompt preserved as an exact prefix; one general local-route mutation appended\n"
        "ROLLBACK_BEHAVIOR=copy the preserved base prompt bytes to the supplied destination path\n"
    )
    created = any(
        (
            ensure_same_or_write(candidate_path, candidate_bytes),
            ensure_same_or_write(original_path, base_bytes),
            ensure_same_or_write(diff_path, diff_text.encode("utf-8")),
            ensure_same_or_write(verification_path, verification.encode("utf-8")),
            ensure_same_or_write(rollback_path, rollback_text.encode("utf-8"), mode=0o755),
        )
    )
    return {
        **mutation,
        "created": created,
        "prompt_path": str(candidate_path),
        "prompt_sha256": candidate_sha,
        "base_sha256": base_sha,
        "record_dir": str(record_dir),
        "diff_path": str(diff_path),
        "verification_path": str(verification_path),
        "rollback_path": str(rollback_path),
    }


def parse_backoff(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--backoff must be comma-separated integers") from exc
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError("--backoff must contain one or more non-negative values")
    return values


def protocol_snapshot(args: argparse.Namespace) -> dict[str, object]:
    return {
        "campaign_schema": CAMPAIGN_SCHEMA,
        "base_path": str(args.base),
        "base_sha256": sha256_file(args.base),
        "runner_path": str(args.runner),
        "runner_sha256": sha256_file(args.runner),
        "bank_path": str(args.bank),
        "bank_sha256": sha256_file(args.bank),
        "model": args.model,
        "reasoning": args.reasoning,
        "case_id": args.case_id,
        "timeout": args.timeout,
        "response_chars": args.response_chars,
        "workers": 1,
    }


def initial_state(args: argparse.Namespace, protocol: dict[str, object]) -> dict[str, object]:
    return {
        "schema": STATE_SCHEMA,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "requested_start": args.start,
        "requested_end": args.end,
        "protocol": protocol,
        "completed": {},
        "pending": None,
        "screen_qualified_rounds": [],
        "screen_champion_round": None,
        "screen_champion_prompt": None,
        "screen_champion_sha256": None,
    }


def load_or_create_state(args: argparse.Namespace, protocol: dict[str, object]) -> dict[str, object]:
    if args.state.is_file():
        state = read_json(args.state)
        if state.get("schema") != STATE_SCHEMA:
            raise RuntimeError(f"unsupported state schema: {state.get('schema')}")
        if state.get("protocol") != protocol:
            raise RuntimeError(
                "campaign protocol changed; start a new state file:\n"
                + json_text({"recorded": state.get("protocol"), "current": protocol})
            )
        state["requested_start"] = min(int(state.get("requested_start") or args.start), args.start)
        state["requested_end"] = max(int(state.get("requested_end") or args.end), args.end)
        return state
    return initial_state(args, protocol)


def save_state(path: Path, state: dict[str, object]) -> None:
    state["updated_at"] = utc_now()
    atomic_write_text(path, json_text(state))


def runner_artifact_archive_mode(runner: Path) -> str:
    """Return the runner's preferred attempt-artifact archive interface."""
    source = runner.read_text(encoding="utf-8", errors="replace")
    if "--archive-attempt-artifacts" in source:
        return "flag"
    if "--artifact-archive-dir" in source:
        return "directory"
    return "none"


def build_runner_command(
    *,
    args: argparse.Namespace,
    round_number: int,
    candidate_path: Path,
    attempt_number: int,
    attempt_dir: Path,
    resume_summary: Path | None,
) -> list[str]:
    command = [
        args.python,
        str(args.runner),
        "--model",
        args.model,
        "--reasoning",
        args.reasoning,
        "--bank",
        str(args.bank),
        "--instructions-file",
        str(candidate_path),
        "--output-dir",
        str(attempt_dir),
        "--cloud-repeats",
        "1",
        "--response-chars",
        str(args.response_chars),
        "--timeout",
        str(args.timeout),
        "--workers",
        "1",
        "--run-label",
        f"e1b{round_number}-attempt-{attempt_number:02d}",
        "--force",
    ]
    if resume_summary is None:
        command.extend(["--case-id", args.case_id])
    else:
        command.extend(["--resume-summary", str(resume_summary)])
    archive_mode = runner_artifact_archive_mode(args.runner)
    if archive_mode == "flag":
        command.append("--archive-attempt-artifacts")
    elif archive_mode == "directory":
        command.extend(["--artifact-archive-dir", str(attempt_dir / "generated-artifacts")])
    return command


def summary_path_from_output(stdout: str, attempt_dir: Path) -> Path | None:
    candidates: list[Path] = []
    for line in stdout.splitlines():
        value = line.strip()
        if value.endswith(".summary.json"):
            candidates.append(Path(value).expanduser())
    candidates.extend(sorted(attempt_dir.glob("*.summary.json")))
    for candidate in reversed(candidates):
        resolved = candidate if candidate.is_absolute() else (ROOT / candidate)
        if resolved.is_file():
            return resolved.resolve()
    return None


def artifact_archive_path(
    summary_path: Path | None,
    summary: dict[str, object] | None,
) -> str:
    if summary_path is None or summary is None:
        return ""
    artifacts = dict(summary.get("artifacts") or {})
    scored_path = Path(str(artifacts.get("scored") or ""))
    if scored_path.is_file():
        for row in read_jsonl(scored_path):
            value = str(row.get("artifact_archive_path") or "")
            if value:
                return value
    return str(summary.get("attempt_artifact_archive_root") or "")


def append_attempt_verification(
    verification_path: Path,
    *,
    round_number: int,
    attempt_number: int,
    command: list[str],
    case_id: str,
    prompt_path: Path,
    prompt_sha256: str,
    resume_summary: Path | None,
    stdout: str,
    stderr: str,
    exit_status: int,
    summary_path: Path | None,
    result: str,
    summary_result: object,
    artifact_archive: str,
    round_completed: bool,
) -> None:
    existing = verification_path.read_text(encoding="utf-8")
    input_value = {
        "case_id": case_id,
        "prompt_path": str(prompt_path),
        "prompt_sha256": prompt_sha256,
        "resume_summary": str(resume_summary) if resume_summary else None,
    }
    prefix = f"ATTEMPT_{attempt_number:03d}"
    block = (
        "\n"
        f"{prefix}_ROUND=e1b{round_number}\n"
        f"{prefix}_COMMAND={shlex.join(command)}\n"
        f"{prefix}_INPUT={json.dumps(input_value, ensure_ascii=False, sort_keys=True)}\n"
        f"{prefix}_LITERAL_STDOUT_BEGIN\n{stdout}"
        + ("\n" if stdout and not stdout.endswith("\n") else "")
        + f"{prefix}_LITERAL_STDOUT_END\n"
        f"{prefix}_LITERAL_STDERR_BEGIN\n{stderr}"
        + ("\n" if stderr and not stderr.endswith("\n") else "")
        + f"{prefix}_LITERAL_STDERR_END\n"
        f"{prefix}_EXIT={exit_status}\n"
        f"{prefix}_SUMMARY={summary_path or ''}\n"
        f"{prefix}_RESULT={result}\n"
        f"{prefix}_SUMMARY_RESULT={json.dumps(summary_result, ensure_ascii=False, sort_keys=True)}\n"
        f"{prefix}_ARTIFACT_ARCHIVE_PATH={artifact_archive}\n"
        f"{prefix}_ROUND_COMPLETED={'yes' if round_completed else 'no'}\n"
        f"{prefix}_PROMOTED=false\n"
    )
    atomic_write_text(verification_path, existing + block)


def infrastructure_interrupted(summary: dict[str, object]) -> bool:
    case_counts = dict(summary.get("case_counts") or {})
    if int(case_counts.get("interrupted", 0)) > 0:
        return True
    error_sources = {
        str(key)
        for key, count in dict(summary.get("by_error_source") or {}).items()
        if int(count or 0) > 0
    }
    return bool(error_sources & INFRASTRUCTURE_SOURCES)


def qualify_summary(
    summary_path: Path,
    *,
    protocol: dict[str, object],
    prompt_sha256: str,
) -> tuple[bool, list[str], dict[str, object]]:
    summary = read_json(summary_path)
    reasons: list[str] = []
    if summary.get("runner_sha256") != protocol["runner_sha256"]:
        reasons.append("runner_sha256_mismatch")
    if summary.get("bank_sha256") != protocol["bank_sha256"]:
        reasons.append("bank_sha256_mismatch")
    if summary.get("instructions_sha256") != prompt_sha256:
        reasons.append("prompt_sha256_mismatch")
    if list(summary.get("selected_case_ids") or []) != [protocol["case_id"]]:
        reasons.append("wrong_case_selection")
    case_counts = dict(summary.get("case_counts") or {})
    if not (
        int(case_counts.get("pass", 0)) == 1
        and int(case_counts.get("fail", 0)) == 0
        and int(case_counts.get("interrupted", 0)) == 0
    ):
        reasons.append("case_not_single_pass")
    artifact_gate = dict(summary.get("artifact_gate") or {})
    required_turns = int(artifact_gate.get("required_turns", 0))
    if not (
        required_turns >= 1
        and int(artifact_gate.get("passed_turns", 0)) == required_turns
        and int(artifact_gate.get("failed_turns", 0)) == 0
    ):
        reasons.append("artifact_gate_not_passed")
    artifacts = dict(summary.get("artifacts") or {})
    scored_path = Path(str(artifacts.get("scored") or ""))
    scored = read_jsonl(scored_path) if scored_path.is_file() else []
    if len(scored) != 1:
        reasons.append("expected_one_scored_turn")
    artifact_evidence: dict[str, object] = {}
    if scored:
        row = scored[0]
        if row.get("status") != "pass" or row.get("passed") is not True:
            reasons.append("scored_turn_not_passed")
        check = dict(row.get("artifact_check") or {})
        if check.get("required") is not True or check.get("passed") is not True:
            reasons.append("real_artifact_check_not_passed")
        role_files = dict(check.get("role_files") or {})
        if set(role_files) != REQUIRED_ARTIFACT_ROLES:
            reasons.append("four_artifact_roles_not_exact")
        file_records = dict(check.get("files") or {})
        role_hashes = {
            role: dict(file_records.get(f"role:{role}") or {}).get("sha256")
            for role in sorted(REQUIRED_ARTIFACT_ROLES)
        }
        if not all(role_hashes.values()):
            reasons.append("artifact_role_hash_missing")
        artifact_evidence = {
            "role_files": role_files,
            "role_sha256": role_hashes,
            "diagnostics": check.get("diagnostics"),
        }
    evidence = {
        "summary": str(summary_path),
        "case_counts": case_counts,
        "artifact_gate": artifact_gate,
        "artifact_evidence": artifact_evidence,
    }
    return not reasons, reasons, evidence


def transient_process_failure(completed: subprocess.CompletedProcess[str]) -> bool:
    combined = (completed.stdout + "\n" + completed.stderr).casefold()
    return any(marker in combined for marker in TRANSIENT_TEXT_MARKERS)


def round_preview(base_text: str, start: int, end: int) -> list[dict[str, object]]:
    round_numbers = list(range(start, min(end, start + 2) + 1))
    if end > start + 2:
        round_numbers.append(end)
    values = []
    for round_number in round_numbers:
        text, metadata = candidate_text(base_text, round_number)
        values.append({
            **metadata,
            "prompt_sha256": sha256_bytes(text.encode("utf-8")),
            "bytes": len(text.encode("utf-8")),
        })
    return values


def self_check(args: argparse.Namespace, base_text: str) -> dict[str, object]:
    hashes: list[str] = []
    base_prefix = base_text if base_text.endswith("\n") else base_text + "\n"
    for round_number in range(MIN_ROUND, MAX_ROUND + 1):
        text, _metadata = candidate_text(base_text, round_number)
        if not text.startswith(base_prefix):
            raise AssertionError(f"base prefix was not preserved at e1b{round_number}")
        hashes.append(sha256_bytes(text.encode("utf-8")))
    if len(hashes) != len(set(hashes)):
        raise AssertionError("candidate generator produced a duplicate SHA-256")
    archive_mode = runner_artifact_archive_mode(args.runner)
    preview_command = build_runner_command(
        args=args,
        round_number=MIN_ROUND,
        candidate_path=args.prompts_dir / f"gpt-6.2-astra-e1b{MIN_ROUND}.md",
        attempt_number=1,
        attempt_dir=args.reports_dir / f"e1b{MIN_ROUND}" / "attempt-01",
        resume_summary=None,
    )
    if archive_mode == "flag" and "--archive-attempt-artifacts" not in preview_command:
        raise AssertionError("runner archive flag was detected but not forwarded")
    if archive_mode == "directory" and "--artifact-archive-dir" not in preview_command:
        raise AssertionError("runner archive directory option was detected but not forwarded")
    if archive_mode == "none" and any(
        option in preview_command
        for option in ("--archive-attempt-artifacts", "--artifact-archive-dir")
    ):
        raise AssertionError("an unsupported artifact archive option was forwarded")
    state_probe = initial_state(args, protocol_snapshot(args))
    expected_screen_fields = {
        "screen_qualified_rounds",
        "screen_champion_round",
        "screen_champion_prompt",
        "screen_champion_sha256",
    }
    if not expected_screen_fields.issubset(state_probe):
        raise AssertionError("screen-only qualification fields are incomplete")
    forbidden_promotion_fields = {
        "qualified_rounds",
        "champion_round",
        "champion_prompt",
        "champion_sha256",
    }
    if forbidden_promotion_fields & set(state_probe):
        raise AssertionError("automatic screen state contains promotion fields")
    with tempfile.TemporaryDirectory(prefix="gpt62-thousand-self-check-") as temporary:
        verification_path = Path(temporary) / "VERIFICATION.txt"
        verification_path.write_text("ITERATION=e1b101\n", encoding="utf-8")
        append_attempt_verification(
            verification_path,
            round_number=MIN_ROUND,
            attempt_number=1,
            command=["python3", "runner.py", "--archive-attempt-artifacts"],
            case_id=args.case_id,
            prompt_path=args.prompts_dir / "gpt-6.2-astra-e1b101.md",
            prompt_sha256=hashes[0],
            resume_summary=None,
            stdout="literal stdout\n",
            stderr="literal stderr\n",
            exit_status=0,
            summary_path=Path(temporary) / "result.summary.json",
            result="infrastructure_interrupted",
            summary_result={"case_counts": {"interrupted": 1}},
            artifact_archive=str(Path(temporary) / "attempt-artifacts"),
            round_completed=False,
        )
        recorded = verification_path.read_text(encoding="utf-8")
        required_record_markers = (
            "ATTEMPT_001_COMMAND=python3 runner.py --archive-attempt-artifacts",
            "ATTEMPT_001_LITERAL_STDOUT_BEGIN\nliteral stdout\n",
            "ATTEMPT_001_LITERAL_STDERR_BEGIN\nliteral stderr\n",
            "ATTEMPT_001_EXIT=0",
            "ATTEMPT_001_RESULT=infrastructure_interrupted",
            "ATTEMPT_001_ROUND_COMPLETED=no",
            "ATTEMPT_001_PROMOTED=false",
        )
        missing_record_markers = [
            marker for marker in required_record_markers if marker not in recorded
        ]
        if missing_record_markers:
            raise AssertionError(
                f"attempt verification record is incomplete: {missing_record_markers}"
            )
        ledger_path = Path(temporary) / "ledger.jsonl"
        append_ledger(ledger_path, {"event": "screen_result", "promoted": True})
        ledger_probe = read_jsonl(ledger_path)
        if len(ledger_probe) != 1 or ledger_probe[0].get("promoted") is not False:
            raise AssertionError("ledger did not force promoted=false")
    return {
        "schema": CAMPAIGN_SCHEMA,
        "mode": "self-check",
        "cloud_model_called": False,
        "range": f"{MIN_ROUND}-{MAX_ROUND}",
        "candidate_count": len(hashes),
        "unique_candidates": len(set(hashes)),
        "base_prefix_preserved": True,
        "requested_end_default": DEFAULT_END,
        "artifact_archive_mode": archive_mode,
        "archive_option_forwarded": archive_mode != "none",
        "automatic_result_name": "screen_qualified",
        "manual_review_required_for_promotion": True,
        "ledger_promoted_for_screen": False,
        "state_screen_fields": sorted(expected_screen_fields),
        "attempt_verification_record_contract": True,
        "runner_command_preview": preview_command,
    }


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not MIN_ROUND <= args.start <= MAX_ROUND:
        parser.error(f"--start must be within {MIN_ROUND}..{MAX_ROUND}")
    if not MIN_ROUND <= args.end <= MAX_ROUND:
        parser.error(f"--end must be within {MIN_ROUND}..{MAX_ROUND}")
    if args.start > args.end:
        parser.error("--start must be <= --end")
    if args.timeout < 1:
        parser.error("--timeout must be >= 1")
    if args.max_resumes < 0:
        parser.error("--max-resumes must be >= 0")
    for path_name in ("base", "runner", "bank"):
        path = getattr(args, path_name)
        if not path.is_file():
            parser.error(f"--{path_name} does not exist: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=MIN_ROUND)
    parser.add_argument("--end", type=int, default=DEFAULT_END)
    parser.add_argument("--max-resumes", type=int, default=5)
    parser.add_argument("--backoff", type=parse_backoff, default=parse_backoff(DEFAULT_BACKOFF))
    parser.add_argument("--stop-on-qualified", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--response-chars", type=int, default=DEFAULT_RESPONSE_CHARS)
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--reasoning", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--prompts-dir", type=Path, default=DEFAULT_PROMPTS_DIR)
    parser.add_argument("--candidate-records-dir", type=Path, default=DEFAULT_CANDIDATE_RECORDS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    args = parser.parse_args()
    for name in (
        "base", "runner", "bank", "prompts_dir", "candidate_records_dir",
        "reports_dir", "state", "ledger",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    validate_args(parser, args)

    base_text = args.base.read_text(encoding="utf-8")
    protocol = protocol_snapshot(args)
    if args.self_check:
        print(json_text(self_check(args, base_text)), end="")
        return 0
    if args.dry_run:
        archive_mode = runner_artifact_archive_mode(args.runner)
        command_preview = build_runner_command(
            args=args,
            round_number=args.start,
            candidate_path=args.prompts_dir / f"gpt-6.2-astra-e1b{args.start}.md",
            attempt_number=1,
            attempt_dir=args.reports_dir / f"e1b{args.start}" / "attempt-01",
            resume_summary=None,
        )
        print(json_text({
            "schema": CAMPAIGN_SCHEMA,
            "mode": "dry-run",
            "cloud_model_called": False,
            "requested_start": args.start,
            "requested_end": args.end,
            "candidate_count": args.end - args.start + 1,
            "timeout": args.timeout,
            "workers": 1,
            "protocol": protocol,
            "artifact_archive_mode": archive_mode,
            "artifact_archive_supported": archive_mode != "none",
            "runner_command_preview": command_preview,
            "preview": round_preview(base_text, args.start, args.end),
        }), end="")
        return 0

    with state_lock(args.state):
        state = load_or_create_state(args, protocol)
        save_state(args.state, state)
        completed = dict(state.get("completed") or {})
        seen_shas = {
            str(value.get("prompt_sha256"))
            for value in completed.values()
            if isinstance(value, dict) and value.get("prompt_sha256")
        }
        seen_shas.add(str(protocol["base_sha256"]))
        generated = 0
        skipped = 0

        for round_number in range(args.start, args.end + 1):
            key = str(round_number)
            if key in completed and not args.generate_only:
                skipped += 1
                continue
            candidate = generate_candidate(
                round_number=round_number,
                base_path=args.base,
                base_text=base_text,
                prompts_dir=args.prompts_dir,
                records_dir=args.candidate_records_dir,
            )
            prompt_sha = str(candidate["prompt_sha256"])
            if prompt_sha in seen_shas and key not in completed:
                raise RuntimeError(f"duplicate candidate SHA at e1b{round_number}: {prompt_sha}")
            seen_shas.add(prompt_sha)
            generated += int(bool(candidate["created"]))
            if candidate["created"]:
                append_ledger(args.ledger, {
                    "event": "candidate_generated",
                    **candidate,
                })
            if args.generate_only:
                continue

            current_protocol = protocol_snapshot(args)
            if current_protocol != protocol:
                raise RuntimeError("runner, bank, base, or execution protocol changed during campaign")
            candidate_path = Path(str(candidate["prompt_path"]))
            candidate_verification_path = Path(str(candidate["verification_path"]))
            pending_value = state.get("pending")
            pending = dict(pending_value) if isinstance(pending_value, dict) else {}
            resume_summary: Path | None = None
            total_attempts = 0
            if int(pending.get("round") or 0) == round_number:
                if pending.get("prompt_sha256") != prompt_sha:
                    raise RuntimeError(f"pending prompt hash mismatch for e1b{round_number}")
                total_attempts = int(pending.get("attempts") or 0)
                summary_value = str(pending.get("resume_summary") or "")
                if summary_value:
                    resume_summary = Path(summary_value)
            elif pending:
                raise RuntimeError(
                    f"state has unfinished e1b{pending.get('round')}; resume it before e1b{round_number}"
                )

            finished = False
            for local_attempt in range(args.max_resumes + 1):
                if local_attempt > 0:
                    delay = args.backoff[min(local_attempt - 1, len(args.backoff) - 1)]
                    append_ledger(args.ledger, {
                        "event": "infrastructure_backoff",
                        "round": round_number,
                        "seconds": delay,
                    })
                    if delay:
                        time.sleep(delay)
                total_attempts += 1
                attempt_dir = args.reports_dir / f"e1b{round_number}" / f"attempt-{total_attempts:02d}"
                attempt_dir.mkdir(parents=True, exist_ok=True)
                command = build_runner_command(
                    args=args,
                    round_number=round_number,
                    candidate_path=candidate_path,
                    attempt_number=total_attempts,
                    attempt_dir=attempt_dir,
                    resume_summary=resume_summary,
                )
                state["pending"] = {
                    "round": round_number,
                    "prompt_path": str(candidate_path),
                    "prompt_sha256": prompt_sha,
                    "attempts": total_attempts,
                    "resume_summary": str(resume_summary) if resume_summary else None,
                    "command": shlex.join(command),
                }
                save_state(args.state, state)
                append_ledger(args.ledger, {
                    "event": "attempt_started",
                    "round": round_number,
                    "attempt": total_attempts,
                    "resume_summary": str(resume_summary) if resume_summary else None,
                    "command": command,
                })
                completed_process = subprocess.run(
                    command,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                atomic_write_text(attempt_dir / "orchestrator.stdout", completed_process.stdout)
                atomic_write_text(attempt_dir / "orchestrator.stderr", completed_process.stderr)
                found_summary = summary_path_from_output(completed_process.stdout, attempt_dir)
                if found_summary is None:
                    transient = transient_process_failure(completed_process)
                    append_attempt_verification(
                        candidate_verification_path,
                        round_number=round_number,
                        attempt_number=total_attempts,
                        command=command,
                        case_id=args.case_id,
                        prompt_path=candidate_path,
                        prompt_sha256=prompt_sha,
                        resume_summary=resume_summary,
                        stdout=completed_process.stdout,
                        stderr=completed_process.stderr,
                        exit_status=completed_process.returncode,
                        summary_path=None,
                        result=(
                            "infrastructure_no_summary"
                            if transient
                            else "runner_error_no_summary"
                        ),
                        summary_result={"summary": None},
                        artifact_archive="",
                        round_completed=False,
                    )
                    append_ledger(args.ledger, {
                        "event": "attempt_without_summary",
                        "round": round_number,
                        "attempt": total_attempts,
                        "returncode": completed_process.returncode,
                        "transient": transient,
                        "promoted": False,
                    })
                    if transient:
                        resume_summary = None
                        continue
                    raise RuntimeError(
                        f"runner produced no summary for e1b{round_number}; "
                        f"see {attempt_dir / 'orchestrator.stderr'}"
                    )
                summary = read_json(found_summary)
                archive_path = artifact_archive_path(found_summary, summary)
                summary_result = {
                    "case_counts": summary.get("case_counts"),
                    "artifact_gate": summary.get("artifact_gate"),
                    "by_error_source": summary.get("by_error_source"),
                }
                append_ledger(args.ledger, {
                    "event": "attempt_finished",
                    "round": round_number,
                    "attempt": total_attempts,
                    "returncode": completed_process.returncode,
                    "summary": str(found_summary),
                    "case_counts": summary.get("case_counts"),
                    "artifact_gate": summary.get("artifact_gate"),
                    "artifact_archive_path": archive_path,
                    "promoted": False,
                })
                if infrastructure_interrupted(summary):
                    append_attempt_verification(
                        candidate_verification_path,
                        round_number=round_number,
                        attempt_number=total_attempts,
                        command=command,
                        case_id=args.case_id,
                        prompt_path=candidate_path,
                        prompt_sha256=prompt_sha,
                        resume_summary=resume_summary,
                        stdout=completed_process.stdout,
                        stderr=completed_process.stderr,
                        exit_status=completed_process.returncode,
                        summary_path=found_summary,
                        result="infrastructure_interrupted",
                        summary_result=summary_result,
                        artifact_archive=archive_path,
                        round_completed=False,
                    )
                    resume_summary = found_summary
                    state["pending"] = {
                        **dict(state["pending"]),
                        "resume_summary": str(found_summary),
                    }
                    save_state(args.state, state)
                    continue

                screen_qualified, reasons, evidence = qualify_summary(
                    found_summary,
                    protocol=protocol,
                    prompt_sha256=prompt_sha,
                )
                status = "screen_qualified" if screen_qualified else "failed"
                append_attempt_verification(
                    candidate_verification_path,
                    round_number=round_number,
                    attempt_number=total_attempts,
                    command=command,
                    case_id=args.case_id,
                    prompt_path=candidate_path,
                    prompt_sha256=prompt_sha,
                    resume_summary=resume_summary,
                    stdout=completed_process.stdout,
                    stderr=completed_process.stderr,
                    exit_status=completed_process.returncode,
                    summary_path=found_summary,
                    result=status,
                    summary_result=summary_result,
                    artifact_archive=archive_path,
                    round_completed=True,
                )
                completion = {
                    "status": status,
                    "round": round_number,
                    "prompt_path": str(candidate_path),
                    "prompt_sha256": prompt_sha,
                    "family": candidate["family"],
                    "variant": candidate["variant"],
                    "attempts": total_attempts,
                    "summary": str(found_summary),
                    "qualification_reasons": reasons,
                    "artifact_evidence": evidence,
                    "artifact_archive_path": archive_path,
                    "manual_review_status": (
                        "pending" if screen_qualified else "not_applicable"
                    ),
                    "promoted": False,
                    "completed_at": utc_now(),
                }
                completed[key] = completion
                state["completed"] = completed
                state["pending"] = None
                if screen_qualified:
                    screen_rounds = [
                        int(value)
                        for value in state.get("screen_qualified_rounds") or []
                    ]
                    if round_number not in screen_rounds:
                        screen_rounds.append(round_number)
                    state["screen_qualified_rounds"] = sorted(screen_rounds)
                    state["screen_champion_round"] = round_number
                    state["screen_champion_prompt"] = str(candidate_path)
                    state["screen_champion_sha256"] = prompt_sha
                save_state(args.state, state)
                append_ledger(args.ledger, {
                    "event": "round_completed",
                    **completion,
                    "screen_qualified": screen_qualified,
                    "promoted": False,
                })
                finished = True
                if screen_qualified and args.stop_on_qualified:
                    print(json_text({
                        "status": "screen_qualified",
                        "round": round_number,
                        "prompt": str(candidate_path),
                        "summary": str(found_summary),
                        "manual_review_status": "pending",
                        "promoted": False,
                        "requested_end": int(state["requested_end"]),
                    }), end="")
                    return 0
                break

            if not finished:
                append_ledger(args.ledger, {
                    "event": "round_pending_after_resume_limit",
                    "round": round_number,
                    "attempts": total_attempts,
                    "resume_summary": str(resume_summary) if resume_summary else None,
                })
                save_state(args.state, state)
                print(json_text({
                    "status": "pending_infrastructure",
                    "round": round_number,
                    "attempts": total_attempts,
                    "resume_summary": str(resume_summary) if resume_summary else None,
                    "round_counted": False,
                    "requested_end": int(state["requested_end"]),
                }), end="")
                return 75

        save_state(args.state, state)
        print(json_text({
            "status": "generated" if args.generate_only else "complete",
            "requested_start": args.start,
            "requested_end": int(state["requested_end"]),
            "generated": generated,
            "skipped_completed": skipped,
            "completed_rounds": len(dict(state.get("completed") or {})),
            "screen_qualified_rounds": state.get("screen_qualified_rounds"),
            "screen_champion_round": state.get("screen_champion_round"),
            "promoted": False,
            "cloud_model_called": not args.generate_only,
        }), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
