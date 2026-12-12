# BGC-Nav experiment artifacts

These ESARBench simulation records cover the component ablations and the
high-altitude guidance reliability analysis. Each JSONL file contains one
record per task. The coordinates are simulator coordinates. The published
records contain the fields used by the analysis script, including reported
and reference locations, the navigation trajectory, elapsed time, completion
status and the stored CDS score.

## Component ablations

The [task manifest](ablation/task_ids.json) contains 88 tasks in the
200–400 m range. Each run uses the same task IDs.

| Record file | Component removed |
| --- | --- |
| [without_laa.jsonl](ablation/without_laa.jsonl) | Local attraction augmentation (LAA) |
| [without_dbp.jsonl](ablation/without_dbp.jsonl) | Directional belief prior (DBP) |
| [without_lem.jsonl](ablation/without_lem.jsonl) | Local exhaustion memory (LEM) |

The [run settings](ablation/run_config.json) record the main field-fusion
parameters from the source logs. The [summary](ablation/summary.csv)
reports scores for the three leave-one-component-out runs.

## High-altitude guidance reliability

The [task and rank manifest](guidance_reliability/task_bins.json) contains
the 211 task IDs shared by [APEX](guidance_reliability/apex.jsonl),
[GOTO](guidance_reliability/goto.jsonl), and
[BGC-Nav](guidance_reliability/ours.jsonl). Reliability is the fraction of
cells in the Claude-scored belief map with a higher score than the
highest-scoring ground-truth target cell. High reliability is rank ≤ 0.10,
medium is 0.10 < rank ≤ 0.30, and low is rank > 0.30. Low and medium bins
include only tasks where the closest target starts at least 100 m away.
The high bin includes all start distances.

The [summary](guidance_reliability/summary.csv) and
[figure](guidance_reliability/reliability.png) show how performance varies
with guidance reliability.

## Reproduce the summaries

From the repository root, run the following with NumPy and SciPy installed.
Creating a figure also requires Matplotlib.

```bash
python3 experiments/summarize.py ablation
python3 experiments/summarize.py guidance_reliability
python3 experiments/summarize.py guidance_reliability --plot reliability.png
```

- **SR** is the fraction of ground-truth targets matched to reported
  positions using one-to-one minimum-distance assignment and a 15 m
  horizontal distance threshold.
- **OSR@30 and OSR@60** are the fractions of ground-truth targets within
  30 m and 60 m, respectively, of any point on the agent's horizontal
  trajectory. SR and OSR each award partial credit on multi-target tasks.
- **CDS** averages the stored clue discovery scores for tasks with reference
  clues and an available score. The `n_cds` column gives the denominator.
- **RS** combines task completion, SR, elapsed time and CDS. The
  `rs_x100` column scales the mean to 100.
