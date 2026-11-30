# Full-study configuration and launch

`config/full_study.json` defines the held-out experiment. The reference run
`full-study-a40-v1` completed all 24,000 evaluations and produced paired
results for all 1,500 questions. For setup, the one-command workflow, and
notebooks, see the [reproduction guide](../README.md).

| Setting | Full study |
| --- | --- |
| Evaluation splits | Test for both datasets; pilot remains validation-only |
| MMLU-Pro questions | 1,000, proportionally stratified by eligible subject population |
| ARC-Challenge questions | 500, sampled from eligible test questions |
| Question selection seed | 42 |
| Distractor seeds | 11, 22, 33 |
| Context budgets | 0, 2048, 4096, 8192, 16384, 32768 tokens |
| Evaluations | 1,500 × (one baseline + 5 lengths × 3 seeds) = 24,000 |
| Batch size | 1, matching the accepted pilot policy |
| GPU | Compatible NVIDIA CUDA GPU with native BF16 and flash SDPA; at least 16.2 GiB usable VRAM |
| Inference | BF16, thinking disabled, flash SDPA, no quantization or KV cache |
| Memory policy | Record observed headroom; no percentage-based execution cutoff |

Model/tokenizer and dataset revisions stay pinned in `config/resources.json`.
WikiText-103 train supplies background streams. Question eligibility is checked
before selection: each fixed question/choice prompt must fit the smallest
nonzero budget, including the reserved answer token. Source choice order is
preserved. Exclusions and proportional subject allocations are saved with the
run. Each baseline is evaluated once; the three background streams share
prefixes across nonzero lengths. No question or choice is truncated.

## Profile validation

The runner supports these profiles:

- `config/pilot.json`: validation splits and a pilot purpose label.
- `config/full_study.json`: test splits and a full-study purpose label.
- `config/smoke.json`: four validation-split evaluations for a pipeline check.

Each profile validates its split, purpose, and scientific settings. Sample counts,
selection seed, batch size, and hardware requirements can be configured, with
positive integer sample counts and supported batch sizes required. Larger
batches still require an accepted benchmark tied to the exact new run,
environment, and GPU; the old pilot benchmark does not certify a different
manifest. The default full study uses batch one.

Question IDs, backgrounds, evaluation plan, inputs, source snapshots,
environment, and output identity are sealed by the existing manifest.
Resume reloads that saved plan and rejects changed sources, packages, inputs,
or hardware. Old pilot results remain preserved; prepare a new full-study
run directory. Finalize source edits before preparing; subsequent edits to
tracked scientific source/configuration require a new preparation.

Full-study analysis figures are labeled **full study**, rather than pilot.
Synthetic validation figures retain their synthetic label. Timing projections
use the configured full-study counts instead of fixed sample counts in code.

## Prepare and inspect without GPU inference

From the repository root, after finalizing the source revision, configure
`TRANSFORMER_CALIBRATION_PERSISTENT_ROOT` to the absolute storage root containing
the checkout, caches, and outputs (for example `/workspace` on this Pod). It is
required even when email is disabled. `scripts/runpod` exports the ignored `.env`;
see `.env.example` for portable path settings. Git is optional for extracted
source ZIPs; source hashes remain authoritative.

```bash
scripts/runpod -m src.run_experiments --config config/full_study.json \
  --run-dir artifacts/runs/full-study-a40-v1 --prepare-only
```

Preparation scans the cached test datasets, samples questions, builds all
backgrounds, verifies every rendered prompt and answer-label token mapping,
reconstructs all 24,000 inputs, and saves a sealed plan. It uses CPU/tokenizer
work and does not load model weights. It can take substantial time at this
size. Inspect `preparation.json`, `config.json`, `selection.json`, and
`audit_prompts/` before explicitly starting inference.

The implementation-time CPU check is saved under
`artifacts/validation/full-study-config/`. Its `report.json` states its scope:
full sample eligibility/selection plus representative prompts through 32K.
The initial November 7 CPU check passed: all 12,032 MMLU-Pro and 1,172 ARC-Challenge
test rows were eligible, 1,000/500 were selected, and 32 representative cases
(two datasets × 16 conditions) reconstructed successfully. It is not a fully
prepared 24,000-input run or GPU validation. Unit tests cover
profile rejection, sampling, test-split loading, and the paired condition matrix.

## Start or resume (GPU work)

Run inference, analysis, and archive verification in one invocation:

```bash
scripts/runpod -m src.run_experiments --resume artifacts/runs/full-study-a40-v1 \
  --analysis-output artifacts/analyses/full-study-a40-v1-analysis \
  --archive artifacts/backups/full-study-a40-v1.tar.gz
```

Use the same command after an interruption during inference. Choose fresh
output paths if analysis or packaging had already created them. Successful
evaluations are saved atomically and skipped on resume. Keep the execution host running and use a
persistent terminal session. The completed batch-one A40 run recorded 17 hours
56 minutes of inference-loop wall time and a conservative peak device use of
14.72 GiB. Allow roughly a day on a comparable host for the entire workflow.
The run reports its measured wall time in `execution-summary.json`; each
saved record includes its device-memory measurements.

## Run analysis and packaging separately

Use these commands after running inference on its own, or to regenerate outputs:

```bash
scripts/runpod -m src.analyze_results --run artifacts/runs/full-study-a40-v1 \
  --config config/analysis.json --output artifacts/analyses/full-study-a40-v1-analysis

scripts/runpod scripts/package_run.py \
  --include artifacts/runs/full-study-a40-v1 artifacts/analyses/full-study-a40-v1-analysis \
  --output artifacts/backups/full-study-a40-v1.tar.gz
```

Analysis preserves the existing 2,000 paired, question-level bootstrap resamples,
MMLU-Pro subject strata, separate seed metrics, baseline comparisons, completeness
reports, CSV tables, and PNG/PDF figures. Incomplete questions are reported and
excluded from paired primary analysis. Copy the archive and checksum sidecars
to independent backup storage and verify them there.

Email is **disabled by default** and requires no setup to run any of these
commands. To opt in, see [email notifications](EMAIL_NOTIFICATIONS.md).
