#!/usr/bin/env python3
"""Score GPQA Diamond physics via a running llama-server on IPv4 loopback.

Download the GPQA authors' dataset.zip explicitly before running. The revision
and digest below identify the exact archive. The optional LUMA_BENCH_KEY
environment variable authenticates requests to a local server.
"""

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import zipfile


REVISION = "56686c06f5e19865c153de0fdb11be3890014df7"
SHA256 = "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc"
SOURCE = f"https://raw.githubusercontent.com/idavidrein/gpqa/{REVISION}/dataset.zip"
DEFAULT_DATA = Path.home() / ".cache/luma/benchmarks/gpqa" / REVISION / "dataset.zip"
LETTERS = "ABCD"
SETTINGS = {
    "seed": 42,
    "temperature": 0.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "max_tokens": 8,
    "cache_prompt": False,
    "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
}


def load_items(path):
    archive = path.read_bytes()
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError("GPQA archive SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        # The public archive password is documented by the dataset authors.
        with zipped.open("dataset/gpqa_diamond.csv", pwd=b"deserted-untie-orchid") as csv_file:
            rows = csv.DictReader(io.TextIOWrapper(csv_file, encoding="utf-8-sig"))
            physics = [row for row in rows if row["High-level domain"] == "Physics"]
    physics.sort(key=lambda row: row["Record ID"])
    random.Random(42).shuffle(physics)
    return physics


def format_item(row):
    answers = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in (1, 2, 3)]
    order = list(range(4))
    random.Random("gpqa-42:" + row["Record ID"]).shuffle(order)
    options = "\n".join(f"{letter}) {answers[i]}" for letter, i in zip(LETTERS, order))
    prompt = f'{row["Question"]}\n\n{options}\n\nReply with just the single letter A, B, C, or D.'
    return prompt, LETTERS[order.index(0)]


def request(port, route, payload=None):
    headers = {}
    key = os.environ.get("LUMA_BENCH_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        if payload is None:
            connection.request("GET", route, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            connection.request("POST", route, json.dumps(payload), headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"local server returned HTTP {response.status} for {route}")
        return json.load(response)
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA, help=f"local ZIP from {SOURCE}")
    parser.add_argument("--port", type=int, help="port of an already-loaded local llama-server")
    parser.add_argument("--limit", type=int, default=86, help="size of fixed shuffled physics subset (1–86)")
    parser.add_argument("--manifest", action="store_true", help="print selected record IDs without inference")
    args = parser.parse_args()
    if not args.manifest and not (args.port and 0 < args.port < 65536):
        parser.error("supply a valid --port or use --manifest")
    if not 1 <= args.limit <= 86:
        parser.error("limit must be in the range 1–86")
    if not args.dataset.is_file():
        parser.error(f"download {SOURCE} and pass its local path with --dataset")
    items = load_items(args.dataset)[:args.limit]
    ids = [row["Record ID"] for row in items]
    report = {
        "benchmark": "GPQA Diamond, Physics, zero-shot direct answer",
        "dataset_url": SOURCE,
        "dataset_sha256": SHA256,
        "record_ids": ids,
        "settings": SETTINGS,
    }
    if args.manifest:
        print(json.dumps(report, indent=2))
        return

    models = request(args.port, "/v1/models")["data"]
    if len(models) != 1:
        parser.error("start llama-server with exactly one loaded benchmark model")
    model = models[0]["id"]
    report["model"] = model
    props = request(args.port, "/props")
    report["model_file"] = Path(props["model_path"]).name
    report["runtime_build"] = props.get("build_info")
    results = []
    for n, row in enumerate(items, 1):
        prompt, expected = format_item(row)
        payload = dict(SETTINGS, model=model, messages=[{"role": "user", "content": prompt}])
        response = request(args.port, "/v1/chat/completions", payload)
        choice = response["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        answer = content if re.fullmatch("[A-D]", content) else None
        results.append({
            "id": row["Record ID"], "answer": answer, "correct": answer == expected,
            "finish_reason": choice["finish_reason"],
        })
        print(f"{n}/{len(items)} {row['Record ID']}", file=sys.stderr, flush=True)
    report["items"] = results
    report["correct"] = sum(result["correct"] for result in results)
    report["invalid"] = sum(result["answer"] is None for result in results)
    report["total"] = len(results)
    report["accuracy"] = report["correct"] / len(results)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
