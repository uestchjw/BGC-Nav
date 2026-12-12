"""Summarize the released BGC-Nav experiment records."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

MAP_SETTINGS = {"aotai2800": 600, "dapeng": 600, "k2": 600, "lopnur": 900}
THETA = 15.0
W_COMP, W_BASE, W_TIME, W_CLUE = 0.1, 0.3, 0.3, 0.3


def traj_points(ao):
    tr = ao.get("trajectory")
    if isinstance(tr, dict):
        tr = next(iter(tr.values()), [])
    return [(p["position"]["x"], p["position"]["y"]) for p in (tr or [])]


def analyze_one(d):
    ao = d["agent_output"]
    gts = [(g["location"]["x"], g["location"]["y"]) for g in d["ground_truth"]["targets"]]
    reps = [(r["x"], r["y"]) for r in (ao.get("reported_positions") or [])]
    n_total = len(gts)
    n_found = 0
    far_hits = 0
    pts = traj_points(ao)
    if n_total > 0 and reps:
        cm = np.zeros((n_total, len(reps)))
        for gi, g in enumerate(gts):
            for ri, r in enumerate(reps):
                cm[gi, ri] = math.hypot(g[0] - r[0], g[1] - r[1])
        ri_, ci_ = linear_sum_assignment(cm)
        for gi, ci in zip(ri_, ci_):
            if cm[gi, ci] <= THETA:
                n_found += 1
                g = gts[gi]
                nemin = min((math.hypot(g[0] - p[0], g[1] - p[1]) for p in pts), default=float("inf"))
                if nemin > 30.0:
                    far_hits += 1
    task_sr = n_found / n_total if n_total else 0.0

    osr30 = osr60 = None
    if n_total > 0:
        if pts:
            nemins = [min(math.hypot(g[0] - p[0], g[1] - p[1]) for p in pts) for g in gts]
            osr30 = sum(1 for x in nemins if x <= 30.0) / n_total
            osr60 = sum(1 for x in nemins if x <= 60.0) / n_total
        else:
            osr30 = osr60 = 0.0

    map_name = d.get("map")
    t_actual = d.get("time_cost", 0)
    t_max = MAP_SETTINGS.get(map_name, 600)
    status = d.get("status")
    completed = 1.0 if status == "Finished" else 0.0
    e_t = max(0, 1 - (t_actual / t_max))
    gt_cues = d.get("ground_truth_cues") or []
    has_clue = len(gt_cues) > 0
    cds = d.get("cds_score")
    cds_for_rs = cds if (has_clue and cds is not None) else 1.0
    rs = W_COMP * completed + task_sr * (W_BASE + W_TIME * e_t) + W_CLUE * cds_for_rs
    return dict(sr=task_sr, rs=rs, cds=(cds if has_clue else None), osr30=osr30, osr60=osr60,
                status=status, n_total=n_total, n_found=n_found, far_hits=far_hits)


EXPERIMENTS = {
    "ablation": ("without_laa", "without_dbp", "without_lem"),
    "guidance_reliability": ("apex", "goto", "ours"),
}
METRICS = ("sr", "osr30", "osr60", "cds", "rs")
COLUMNS = (
    "run", "bin", "n_tasks", "sr_pct", "osr30_pct", "osr60_pct",
    "cds_pct", "rs_x100", "n_cds",
)


def summarize(directory, experiment):
    if experiment == "ablation":
        task_ids = json.loads((directory / "task_ids.json").read_text())["task_ids"]
        bins = {"all": task_ids}
    else:
        manifest = json.loads((directory / "task_bins.json").read_text())
        bins = {name: [task["task_id"] for task in entries] for name, entries in manifest.items()}

    summary = []
    for run in EXPERIMENTS[experiment]:
        with (directory / f"{run}.jsonl").open() as stream:
            records = [json.loads(line) for line in stream]
        by_id = {record["task_id"]: analyze_one(record) for record in records}
        expected = {task_id for group in bins.values() for task_id in group}
        if len(by_id) != len(records) or by_id.keys() != expected:
            raise ValueError(f"{run} does not match the task manifest")
        for name, ids in bins.items():
            scores = {metric: [by_id[tid][metric] for tid in ids if by_id[tid][metric] is not None]
                      for metric in METRICS}
            means = [f"{100 * np.mean(values):.2f}" if values else "" for values in scores.values()]
            summary.append(dict(zip(COLUMNS, [run, name, len(ids), *means, len(scores["cds"])])))
    return summary


def plot_guidance(rows, path):
    import matplotlib.pyplot as plt

    labels = {"apex": "APEX", "goto": "GOTO", "ours": "BGC-Nav"}
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
    for axis, column, title in zip(axes, ("sr_pct", "rs_x100", "osr30_pct"),
                                   ("SR (%)", "RS", "OSR@30 (%)")):
        for run, label in labels.items():
            values = [float(row[column]) for row in rows if row["run"] == run]
            axis.plot(("low", "mid", "high"), values, marker="o", label=label)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend()
    figure.supxlabel("High-altitude guidance reliability")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--plot", type=Path, help="Save a figure for the guidance experiment.")
    args = parser.parse_args()
    if args.plot and args.experiment != "guidance_reliability":
        parser.error("--plot applies to guidance_reliability")
    directory = Path(__file__).resolve().parent / args.experiment
    rows = summarize(directory, args.experiment)
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.plot:
        plot_guidance(rows, args.plot)


if __name__ == "__main__":
    main()
