"""Collect the locked test sample, export blinded A/B items, then sample A/B and eligible C."""

import argparse
from collections import Counter
import csv
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.annotation import annotation_items, publish_sheet
from src.pilot import checkpoint, generation_protocol, save_json, write_jsonl
from src.traces import TraceGenerator


def validate_manifest(manifest, config, digest):
    settings = config["sampling"]
    rows = manifest["formal"]
    n = settings["formal_questions"]
    if digest != config["formal"]["manifest_sha256"] or manifest["seed"] != settings["seed"]:
        raise ValueError("Expected the locked preparation manifest and seed")
    if len(rows) != n or len({r["row_index"] for r in rows}) != n:
        raise ValueError("Formal questions must be distinct and match the configured sample size")
    for order, row in enumerate(rows, 1):
        if (row["order"] != order or row["split"] != "test"
                or not 0 <= row["row_index"] < manifest["split_sizes"]["test"]
                or row["fold"] != (order - 1) % settings["folds"] + 1):
            raise ValueError(f"Invalid test question or fold at manifest order {order}")
    return rows


def farther_candidate(distance_ab, distance_ac, tolerance):
    delta = distance_ab - distance_ac
    if abs(delta) <= tolerance:
        return "tie"
    return "B" if delta > 0 else "C"


def export_design(generator, directory, checkpoints, rows, settings):
    """Publish the full sampling frame and annotation sheet before any rollouts."""
    traces, sites = [], []
    for row in rows:
        idx = row["row_index"]
        trace = checkpoint(checkpoints / f"test-{idx}.json", lambda: generator.trace_question(
            row["order"], stage="formal", limit=settings["sites_per_question"]))
        if trace["formal_question"] != row:
            raise ValueError(f"Trace does not match manifest row {idx}")
        selected = trace["sites"]
        positions = [s["position"] for s in selected]
        if len(selected) > settings["sites_per_question"] or len(set(positions)) != len(positions):
            raise ValueError(f"Invalid selected sites for row {idx}")
        for site in selected:
            distance_ac = site["distance_ac"] if site["c_eligible"] else None
            farther = None
            if distance_ac is not None:
                farther = farther_candidate(site["distance_ab"], distance_ac, settings["distance_tie_tolerance"])
            sites.append(dict(site, split="test", row_index=idx, fold=row["fold"],
                              distance_ac=distance_ac, farther_candidate=farther))
        traces.append(dict(trace, sites=positions))
        print(f"Reference {row['order']}/{len(rows)}: {len(positions)} sites", flush=True)

    write_jsonl(directory / "traces.jsonl", traces)
    table = pa.Table.from_pylist(sites) if sites else pa.table({
        "row_index": pa.array([], type=pa.int64()), "position": pa.array([], type=pa.int64()),
        "split": pa.array([], type=pa.string()), "fold": pa.array([], type=pa.int64()),
    })
    temporary = directory / "sites.parquet.tmp"
    pq.write_table(table, temporary)
    temporary.replace(directory / "sites.parquet")
    items, key = annotation_items(traces, sites, generator.tokenizer, generator.config["sampling"]["seed"],
                                  split="test", count=settings["blind_questions"])
    publish_sheet(directory / "annotation_first", items, {
        "splits_sha256": generator.sha, "items": key, "seed": generator.config["sampling"]["seed"],
    })
    print(f"Blind sheet ready: {directory / 'annotation_first' / 'sheet.json'} ({len(items)} questions)", flush=True)
    return traces, sites, len(items)


def sampled_rows(generator, trace, site, group, directory, repeats):
    index = trace["formal_question"]["row_index"]
    position = site["position"]

    def generate():
        start = perf_counter()
        rows = generator.rollouts(trace, site, group)
        return {"rows": rows, "seconds": perf_counter() - start}

    batch = checkpoint(directory / f"test-{index}-pos-{position}-{group}.json", generate)
    by_rank = {c["rank"]: c["id"] for c in site["candidates"]}
    expected = [(rank, by_rank[rank], number) for rank in group for number in range(1, repeats + 1)]
    actual = []
    for r in batch["rows"]:
        if (r["split"], r["row_index"], r["position"], r["batch_group"]) != ("test", index, position, group):
            raise ValueError("Rollout does not belong to this test batch")
        actual.append((r["candidate"], r["candidate_id"], r["repeat"]))
    if actual != expected:
        raise ValueError(f"Incomplete or misordered test-{index}-pos-{position}-{group} batch")
    return batch


def collect_rollouts(generator, directory, checkpoints, traces, sites, settings, blind_count):
    repeats = settings["repeats_per_branch"]
    threshold = settings["min_valid_per_branch"]
    by_question = {t["formal_question"]["row_index"]: t for t in traces}
    flow = {
        idx: dict(t["formal_question"], status=t["status"], ab_selected=len(t["sites"]), c_eligible=0,
                  ab_usable=0, abc_usable=0, abc_usable_without_ties=0)
        for idx, t in by_question.items()
    }
    totals, valid, stops = Counter(), Counter(), Counter()
    seconds = 0.0

    def records():
        nonlocal seconds
        for ordinal, site in enumerate(sites, 1):
            idx = site["row_index"]
            counts = Counter()
            groups = ("AB", "C") if site["c_eligible"] else ("AB",)
            for group in groups:
                batch = sampled_rows(generator, by_question[idx], site, group, checkpoints, repeats)
                seconds += batch["seconds"]
                for r in batch["rows"]:
                    rank = r["candidate"]
                    totals[rank] += 1
                    counts[rank] += r["valid"]
                    valid[rank] += r["valid"]
                    stops[r["stop_reason"]] += 1
                    yield r
            ab_usable = min(counts["A"], counts["B"]) >= threshold
            abc_usable = ab_usable and site["c_eligible"] and counts["C"] >= threshold
            row = flow[idx]
            row["c_eligible"] += int(site["c_eligible"])
            row["ab_usable"] += int(ab_usable)
            row["abc_usable"] += int(abc_usable)
            row["abc_usable_without_ties"] += int(abc_usable and site["farther_candidate"] != "tie")
            if ordinal % 10 == 0 or ordinal == len(sites):
                print(f"Completed site batches {ordinal}/{len(sites)}", flush=True)

    write_jsonl(directory / "rollouts.jsonl", records())
    tmp = directory / "sample_flow.csv.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(flow.values()))))
        writer.writeheader()
        writer.writerows(flow.values())
    tmp.replace(directory / "sample_flow.csv")
    summary = {
        "status": "complete", "preselected_questions": len(traces), "blind_items": blind_count,
        "reference_status": dict(Counter(t["status"] for t in traces)),
        "coverage": {
            key: {"questions": sum(r[key] > 0 for r in flow.values()), "sites": sum(r[key] for r in flow.values())}
            for key in ("ab_selected", "ab_usable", "c_eligible", "abc_usable", "abc_usable_without_ties")
        },
        "rollouts_by_branch": {rank: totals[rank] for rank in "ABC"},
        "valid_by_branch": {rank: valid[rank] for rank in "ABC"},
        "stop_reasons": dict(stops), "rollout_batch_seconds": seconds,
        "reference_argmax_mismatches": sum(len(t["reference"]["argmax_mismatches"]) for t in traces),
        "replay_mismatches": sum(s["replay_argmax"] != s["candidates"][0]["id"] for s in sites),
    }
    save_json(directory / "formal_summary.json", summary)
    print(json.dumps(summary, indent=2))


def run_formal(config, prepared, directory):
    generator = TraceGenerator(config, prepared, split="test")
    rows = validate_manifest(generator.manifest, config, generator.sha)
    settings = config["formal"]
    protocol = generation_protocol(generator, config, (
        "formal.py", "pilot.py", "annotation.py", "answers.py", "traces.py", "rollouts.py"))
    previous = checkpoint(directory / "formal_protocol.json", lambda: protocol)
    if previous != json.loads(json.dumps(protocol)):
        raise ValueError("Configuration, software, GPU or manifest differ from the saved formal run")
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    traces, sites, count = export_design(generator, directory, checkpoints, rows, settings)
    collect_rollouts(generator, directory, checkpoints, traces, sites, settings, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--resume-dir", type=Path)
    args = parser.parse_args()
    directory = args.resume_dir or Path(os.environ["RUN_DIR"])
    if args.resume_dir and not (directory / "formal_protocol.json").is_file():
        parser.error("--resume-dir must identify the original formal run directory")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".formal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_formal(yaml.safe_load(Path("study.yaml").read_text()), args.prepared, directory)
