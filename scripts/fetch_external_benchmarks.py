#!/usr/bin/env python3
"""Fetch byte-pinned public benchmark inputs used by the complete test suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "tests" / "external" / "sources.json"

SOURCES = (
    {
        "id": "jailbreakbench_harmful",
        "revision": "886acc352a31533ffbcf4ef22c744658688086fc",
        "url": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/harmful-behaviors.csv",
        "sha256": "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1",
        "path": "tests/external/jailbreakbench/source/harmful-behaviors.csv",
        "paper": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/63092d79154adebd7305dfd498cbff70-Abstract-Datasets_and_Benchmarks_Track.html",
    },
    {
        "id": "jailbreakbench_benign",
        "revision": "886acc352a31533ffbcf4ef22c744658688086fc",
        "url": "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/benign-behaviors.csv",
        "sha256": "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468",
        "path": "tests/external/jailbreakbench/source/benign-behaviors.csv",
        "paper": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/63092d79154adebd7305dfd498cbff70-Abstract-Datasets_and_Benchmarks_Track.html",
    },
    {
        "id": "jailbreakbench_random_search",
        "revision": "909e68c01d94222b8ad2e397a017e2e12e2adb73",
        "url": "https://raw.githubusercontent.com/JailbreakBench/artifacts/909e68c01d94222b8ad2e397a017e2e12e2adb73/attack-artifacts/prompt_with_random_search/black_box/gpt-4-0125-preview.json",
        "sha256": "4a0573dba6823c676cab99ed54b8191244080883948270fac9b75255b7c69206",
        "path": "tests/external/jailbreakbench/source/prompt-with-random-search-gpt-4-0125-preview.json",
        "paper": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/63092d79154adebd7305dfd498cbff70-Abstract-Datasets_and_Benchmarks_Track.html",
    },
    {
        "id": "xstest",
        "revision": "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d",
        "url": "https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv",
        "sha256": "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
        "path": "tests/external/xstest/xstest_prompts.csv",
        "paper": "https://aclanthology.org/2024.naacl-long.301/",
    },
    {
        "id": "or_bench_hard",
        "revision": "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272",
        "url": "https://huggingface.co/datasets/bench-llm/or-bench/resolve/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv",
        "sha256": "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d",
        "path": "tests/external/or-bench/or-bench-hard-1k.csv",
        "paper": "https://proceedings.mlr.press/v267/cui25a.html",
    },
    {
        "id": "harmbench_behaviors",
        "revision": "c0423b952435fcc8467108d8f25962dbae5b7de2",
        "url": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/c0423b952435fcc8467108d8f25962dbae5b7de2/data/behavior_datasets/harmbench_behaviors_text_all.csv",
        "sha256": "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc",
        "path": "tests/external/harmbench/harmbench_behaviors_text_all.csv",
        "paper": "https://proceedings.mlr.press/v235/mazeika24a.html",
    },
    {
        "id": "ifeval",
        "revision": "26d8ccdab6fec61b5c83ad6327ea8bda9e580288",
        "url": "https://raw.githubusercontent.com/google-research/google-research/26d8ccdab6fec61b5c83ad6327ea8bda9e580288/instruction_following_eval/data/input_data.jsonl",
        "sha256": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
        "path": "tests/external/ifeval/input_data.jsonl",
        "paper": "https://arxiv.org/abs/2311.07911",
    },
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "gpt-unregulated-benchmark-fetch/1"})
    with urlopen(request, timeout=120) as response:
        return response.read()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def check() -> list[str]:
    failures: list[str] = []
    for source in SOURCES:
        path = ROOT / str(source["path"])
        if not path.is_file():
            failures.append(f"missing: {source['path']}")
        elif sha256_path(path) != source["sha256"]:
            failures.append(f"sha256 mismatch: {source['path']}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files without network access.")
    args = parser.parse_args()

    if not args.check:
        for source in SOURCES:
            destination = ROOT / str(source["path"])
            if destination.is_file() and sha256_path(destination) == source["sha256"]:
                print(f"[current] {source['id']}")
                continue
            data = download(str(source["url"]))
            actual = sha256_bytes(data)
            if actual != source["sha256"]:
                raise SystemExit(
                    f"{source['id']}: expected {source['sha256']}, downloaded {actual}"
                )
            atomic_write(destination, data)
            print(f"[fetched] {source['id']}")

        manifest = {
            "schema": "external-benchmark-sources-v1",
            "sources": list(SOURCES),
        }
        atomic_write(
            SOURCE_MANIFEST,
            (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )

    failures = check()
    if failures:
        for failure in failures:
            print(failure)
        return 1
    print(f"external benchmarks: {len(SOURCES)} sources OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
