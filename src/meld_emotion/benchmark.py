"""Measure single-request latency of a bundle on this machine, with fixed inputs and threads."""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .predict import EmotionPredictor, Line

# Invented lines, so the benchmark needs no MELD data.
CASES = {
    "short": (Line("No way!"), []),
    "typical": (Line("You did what with my car?"), [
        Line("I have to tell you something."), Line("Okay, what is it?"), Line("I sold it this morning.")]),
    "full_input": (Line("I really thought that this time everything was going to work out for us."), [
        Line("We checked every box on the list, and then went back and checked them all again. " * 4)] * 3),
}


def measure(predictor, repeats=200, warmup=20, rounds=5):
    """Time the whole call a user waits for: tokenizing, the model and calibration.

    Cases take turns over several rounds, so a slow spell on the machine shows as a spread
    between rounds instead of landing on one case.
    """
    times = {name: [] for name in CASES}
    for _ in range(rounds):
        for name, (line, context) in CASES.items():
            for _ in range(warmup):
                predictor.predict(line, context)
            batch = []
            for _ in range(repeats):
                started = perf_counter()
                predictor.predict(line, context)
                batch.append((perf_counter() - started) * 1000)
            times[name].append(batch)
    results = {}
    for name, (line, context) in CASES.items():
        medians = [float(np.median(batch)) for batch in times[name]]
        results[name] = {
            "tokens": len(predictor.encode(line, context)["input_ids"]),
            "p50_ms": float(np.percentile(times[name], 50)), "p95_ms": float(np.percentile(times[name], 95)),
            "round_p50_range_ms": [min(medians), max(medians)],
        }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=100, help="Timed calls per case and round")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--machine", default=platform.processor() or platform.machine(),
                        help="Short hardware description to store with the result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.repeats, args.rounds, args.threads) < 1:
        parser.error("--repeats, --rounds and --threads must be positive")
    torch.set_num_threads(args.threads)
    started = perf_counter()
    predictor = EmotionPredictor(args.bundle, args.device)
    load_seconds = perf_counter() - started
    result = {
        "machine": args.machine, "system": f"{platform.system()} {platform.machine()}",
        "logical_cpus": os.cpu_count(), "device": args.device, "threads": args.threads,
        "rounds": args.rounds, "repeats_per_round": args.repeats, "load_seconds": load_seconds,
        "versions": {name: version(name) for name in ("torch", "transformers")},
        "latency": measure(predictor, args.repeats, rounds=args.rounds),
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
