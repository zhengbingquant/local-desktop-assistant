#!/usr/bin/env python3
"""Measure uncached prefill and fixed-length decode on a running local llama-server."""
import argparse
import json
import os
from statistics import median
from urllib.request import ProxyHandler, HTTPRedirectHandler, build_opener, Request


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    opener = build_opener(ProxyHandler({}), NoRedirect())
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("LUMA_BENCH_KEY"):
        headers["Authorization"] = f"Bearer {key}"

    def post(path, body):
        request = Request(f"http://127.0.0.1:{args.port}/{path}",
                          data=json.dumps(body).encode(), headers=headers)
        with opener.open(request, timeout=600) as response:
            return json.load(response)

    passage = "Read the following sequence and explain how to compute a running total.\n"
    passage += "\n".join(f"Record {i} contains {3*i+7} units." for i in range(150))
    tokens = post("tokenize", {"content": passage, "add_special": True})["tokens"][:512]
    if len(tokens) != 512:
        raise ValueError("Benchmark requires exactly 512 input tokens")
    runs = []
    for _ in range(4):  # one warm-up, three measured repetitions
        response = post("completion", {"prompt": tokens, "n_predict": 64, "temperature": 0,
                                       "seed": 42, "ignore_eos": True, "cache_prompt": False})
        timing = response["timings"]
        if (timing["prompt_n"], timing["predicted_n"]) != (512, 64):
            raise ValueError(f"Unexpected token counts: {timing}")
        runs.append({k: timing[k] for k in ("prompt_n", "prompt_per_second", "predicted_n",
                                             "predicted_per_second", "draft_n", "draft_n_accepted")
                     if k in timing})
    print(json.dumps({"runs": runs[1:], "median_prefill": median(r["prompt_per_second"] for r in runs[1:]),
                      "median_decode": median(r["predicted_per_second"] for r in runs[1:])}, indent=2))


if __name__ == "__main__":
    main()
