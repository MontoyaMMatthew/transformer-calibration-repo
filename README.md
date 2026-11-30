# Reproduce the Qwen3-4B calibration study

The full study uses 1,000 MMLU-Pro and 500 ARC-Challenge questions from the held-out test splits. Each question is scored once without background text and at five context lengths through 32,768 tokens with three distractor seeds. The run produces **24,000 evaluations at batch size 1**, paired calibration metrics and confidence intervals, figures, and a checksummed archive. [Study configuration and protocol](docs/FULL_STUDY.md)

## Compute and runtime

- **GPU.** Use one visible NVIDIA CUDA GPU with native BF16, PyTorch Flash SDPA, and at least **16.2 GiB of usable VRAM**. The completed A40 run peaked at **14.12 GiB reserved by PyTorch** and **14.72 GiB of conservative total device use**, including memory outside the PyTorch allocator. The runner's 16.2 GiB startup requirement adds about 10% headroom to that total. The 48 GB A40 is the measured reference.
- **Time.** The completed A40 inference loop took **17 hours 56 minutes**, including prompt reconstruction and saving results during inference. Allow **roughly a day** for the full pipeline on a comparable host, including setup, CPU preparation, analysis, and packaging. First-time downloads and host speed affect the total.
- **Storage.** Put the checkout on persistent storage with at least 30 GiB free as a planning allowance. The model, datasets, and prepared cache used about 9.4 GiB on the reference checkout. The compressed full-study archive was about 359 MiB, with the raw run and plots also saved separately.

## Set up the environment and resources

Choose one of the two environment setups below. Both use the same resource download and full-study commands.

### Runpod

1. Start a GPU Pod with the **Runpod PyTorch 2.8.0** template and persistent storage mounted at `/workspace`. The reference environment used Python 3.12 and PyTorch 2.8.0+cu128. The matching image is `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. [Runpod PyTorch templates](https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpod-templates/reference/pytorch.md) · [Persistent network volumes](https://docs.runpod.io/storage/network-volumes)
2. Extract the entire submitted project under `/workspace`, preserving the `config/`, `scripts/`, `src/`, and `notebooks/` directories. Open a **Bash terminal on that GPU machine**. Use the repository root, the directory containing this README. Adjust the first path below to match where you extracted the project.
3. Create the project environment.

~~~bash
cd /workspace/transformer-calibration/transformer-calibration-repo
export TRANSFORMER_CALIBRATION_PERSISTENT_ROOT=/workspace

bash scripts/setup_runpod.sh
~~~

### Linux NVIDIA GPU host without Runpod

Use a 64-bit x86 Linux workstation or server with Python 3.12, its `venv` module, and an installed NVIDIA driver compatible with CUDA 12.8. The GPU and storage requirements above also apply. Extract the whole project onto persistent storage, open Bash, and replace the first path with the repository root. The commands install the reference run’s PyTorch build and pinned project packages in a local environment. [Official PyTorch CUDA 12.8 wheels](https://download.pytorch.org/whl/cu128/torch/)

~~~bash
cd /path/to/transformer-calibration-repo
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.runpod-overlay.txt
.venv/bin/python -m pip check

if [[ ! -e .env ]]; then
  printf 'TRANSFORMER_CALIBRATION_PERSISTENT_ROOT=%q\n' "$(pwd -P)" > .env
fi
~~~

If you already have a `.env` from another checkout, update its paths to the current checkout and storage root. If your host sets cache variables such as `HF_HOME` or `TMPDIR`, point them to directories under that persistent root. On a multi-GPU host, use `export CUDA_VISIBLE_DEVICES=0` before running the commands, with the index of the GPU assigned to you.

### Check the GPU and download resources

Run this block from the repository root on either host. The local launcher `scripts/runpod` reads `.env` and invokes `.venv/bin/python` on both hosts. The commands check GPU compatibility, download the pinned model and datasets, and check the local cache.

~~~bash
nvidia-smi
chmod +x scripts/runpod
scripts/runpod -c 'from pathlib import Path; from src.artifacts import read; from src.inference import hardware; print(hardware(read(Path("config/full_study.json"))))'
scripts/runpod scripts/download_resources.py
scripts/runpod scripts/download_resources.py --offline
~~~

Email is optional and off by default. Configure it before starting the study if you want inference progress and a final email after archive verification. [Email setup, delivery test, and usage](docs/EMAIL_NOTIFICATIONS.md)

## Run the full study with one command

After setup, paste this block **from the repository root on the GPU machine**. This single runner invocation performs preparation, inference, analysis, and archive verification. You can use it as the entire study workflow and skip the individual commands below. For a long remote run, use an SSH session with a terminal multiplexer such as `tmux`.

~~~bash
mkdir -p artifacts/logs
set -o pipefail

PYTHONUNBUFFERED=1 scripts/runpod -m src.run_experiments \
  --config config/full_study.json \
  --run-dir artifacts/runs/full-study-repro \
  --analysis-output artifacts/analyses/full-study-repro-analysis \
  --archive artifacts/backups/full-study-repro.tar.gz \
  2>&1 | tee -a artifacts/logs/full-study-repro-console.log
~~~

If inference is interrupted after preparation finishes, repeat the command with `--resume artifacts/runs/full-study-repro` in place of the `--config` and `--run-dir` lines. The runner skips validated results already on disk. Keep the same source revision, environment, and GPU when resuming. If analysis or packaging already created its output, choose fresh analysis and archive paths. For a new run, choose a new run directory and new output paths.

## Run each stage individually

Use these commands in order as an alternative to the one-command workflow. Run each from the same repository root after setup.

1. **Prepare the study.** Select the test questions, construct the prompts and background streams, and seal all 24,000 inputs in the run directory.

   ~~~bash
   scripts/runpod -m src.run_experiments \
     --config config/full_study.json \
     --run-dir artifacts/runs/full-study-repro \
     --prepare-only
   ~~~

2. **Score the prompts.** Run batch-one GPU inference and save each evaluation as it completes. Use the same command to resume interrupted inference.

   ~~~bash
   scripts/runpod -m src.run_experiments \
     --resume artifacts/runs/full-study-repro
   ~~~

3. **Generate the results.** Read the saved scores and create metric tables, 2,000-resample paired bootstrap intervals, and PNG/PDF figures. `completeness_report.json` should report **24,000 saved evaluations and 1,500 paired-complete questions**.

   ~~~bash
   scripts/runpod -m src.analyze_results \
     --run artifacts/runs/full-study-repro \
     --config config/analysis.json \
     --output artifacts/analyses/full-study-repro-analysis
   ~~~

4. **Package and verify.** Bundle the run and analysis, verify the archive members, and write SHA-256 checksum files. Copy the archive and its checksum files together to keep a portable copy of the results.

   ~~~bash
   scripts/runpod scripts/package_run.py \
     --include artifacts/runs/full-study-repro artifacts/analyses/full-study-repro-analysis \
     --output artifacts/backups/full-study-repro.tar.gz

   (cd artifacts/backups && sha256sum -c full-study-repro.tar.gz.sha256)
   ~~~

## Run from a notebook instead

Run either notebook in **JupyterLab on the GPU host**. On Runpod, open **Connect → Jupyter Lab** under the Pod's HTTP services. On another Linux GPU host, complete the Linux environment setup above, then run `jupyter lab` from the repository root if JupyterLab is installed. Browse to `notebooks/` and open the notebook with a Python 3 kernel. The notebooks use the repository's project environment to launch the study. [Runpod JupyterLab connection instructions](https://docs.runpod.io/pods/connect-to-a-pod#jupyterlab)

- [Reproduce the full study](notebooks/full_study_reproduction.ipynb) runs environment setup, all 24,000 evaluations, analysis, and packaging. It checks the result counts and displays example plots.
- [Quick smoke test](notebooks/pilot_pipeline_walkthrough.ipynb) runs just four real GPU evaluations to check that the pipeline works on the host.
