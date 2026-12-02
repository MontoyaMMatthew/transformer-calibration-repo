# Reproduce the Qwen3-4B calibration study

The full study uses 1,000 MMLU-Pro and 500 ARC-Challenge questions from the held-out test splits. Each question is scored once without background text and at five context lengths through 32,768 tokens with three distractor seeds. The run produces **24,000 evaluations at batch size 1**, paired calibration metrics and confidence intervals, figures, and a checksummed archive. [Study configuration and protocol](docs/FULL_STUDY.md)

Extract the supplied ZIP on the GPU machine. Keep the folders together and run commands from the extracted project folder, the directory containing this README.

After setting up the environment, one can use the cli detailed below or there is also a notebook that one can use to run a smoke test or the 640-evaluation pilot, and there is a notebook to reproduce the full test. All of this is detailed below.

## Compute and runtime

- **GPU.** Use one visible NVIDIA CUDA GPU with native BF16, PyTorch Flash SDPA, and at least **16.2 GiB of usable VRAM**. The completed A40 run peaked at **14.12 GiB reserved by PyTorch** and **14.72 GiB of conservative total device use**, including memory outside the PyTorch allocator. The runner's 16.2 GiB startup requirement adds about 10% headroom to that total. The 48 GB A40 is the measured reference.
- **Time.** The completed A40 inference loop took **17 hours 56 minutes**, including prompt reconstruction and saving results during inference. Allow **roughly a day** for the full pipeline on a comparable host, including setup, CPU preparation, analysis, and packaging. First-time downloads and host speed affect the total.
- **Storage.** Extract the project to persistent storage with at least 30 GiB free as a planning allowance. The model, datasets, and prepared cache used about 9.4 GiB in the reference run. The compressed full-study archive was about 359 MiB, with the raw run and plots also saved separately.

## Set up the environment and resources

Choose one of the two environment setups below. Both use the same resource download and full-study commands.

### Runpod

1. Start a GPU Pod with the **Runpod PyTorch 2.8.0** template and persistent storage mounted at `/workspace`. The reference environment used Python 3.12 and PyTorch 2.8.0+cu128. The matching image is `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. [Runpod PyTorch templates](https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpod-templates/reference/pytorch.md) · [Persistent network volumes](https://docs.runpod.io/storage/network-volumes)
2. Extract the ZIP so that this README is at `/workspace/transformer-calibration-repo/README.md`, beside the `config/`, `scripts/`, `src/`, and `notebooks/` folders. Open a **Bash terminal on the GPU machine**. If you extracted the ZIP elsewhere, adjust the first command below.
3. Create the project environment.

~~~bash
cd /workspace/transformer-calibration-repo
export TRANSFORMER_CALIBRATION_PERSISTENT_ROOT=/workspace

bash scripts/setup_runpod.sh
~~~

### Linux NVIDIA GPU host without Runpod

Use a 64-bit x86 Linux workstation or server with Python 3.12, its `venv` module, and an installed NVIDIA driver compatible with CUDA 12.8. The GPU and storage requirements above also apply. Extract the ZIP onto persistent storage, open Bash, and replace the first path with the extracted project folder. The commands install the reference run’s PyTorch build and pinned project packages in a local environment. [Official PyTorch CUDA 12.8 wheels](https://download.pytorch.org/whl/cu128/torch/)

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

If you moved the project folder after setting it up, update any paths in `.env` to the new location. If your host sets cache variables such as `HF_HOME` or `TMPDIR`, point them to directories under the persistent root. On a multi-GPU host, use `export CUDA_VISIBLE_DEVICES=0` before running the commands, with the index of the GPU assigned to you.

### Paths in `.env`

The setup commands above create `.env` for you. For manual setup, the only required path is `TRANSFORMER_CALIBRATION_PERSISTENT_ROOT`. Set it to the absolute path of the extracted project folder, or to a persistent parent directory such as `/workspace` on Runpod. If you extract the ZIP to `/home/researcher/transformer-calibration-repo`, this is a complete minimal `.env`. [Example environment file](.env.example)

~~~bash
TRANSFORMER_CALIBRATION_PERSISTENT_ROOT='/home/researcher/transformer-calibration-repo'
~~~

The project creates the following directories in the project folder. Add a variable to `.env` only when you want to override its default. Use an absolute path inside the persistent root.

| Optional variable | Default relative to the project folder | What it controls |
| --- | --- | --- |
| `HF_HOME` | `cache/huggingface/` | General Hugging Face settings and cache data. |
| `HF_HUB_CACHE` | `cache/huggingface/hub/` | Downloaded model weights, tokenizer files, and dataset snapshots. |
| `HF_DATASETS_CACHE` | `cache/huggingface/datasets/` | Datasets prepared locally from the downloaded files. |
| `TRANSFORMER_CALIBRATION_ARTIFACTS` | `artifacts/` | Base directory for setup and resource reports, which go in its `environment/` subdirectory. |
| `MPLCONFIGDIR` | `cache/matplotlib/` | Matplotlib settings and font cache. The generated figures go in the analysis output directory. |
| `PIP_CACHE_DIR` | `cache/pip/` | Download cache for pip when this setting is loaded. Installed packages go in `.venv/`. |

For example, with the project under `/workspace`, this shares the downloaded model and dataset snapshots with another copy of the project on the same volume. The prepared datasets and other caches use the default directories in each copy.

~~~bash
TRANSFORMER_CALIBRATION_PERSISTENT_ROOT='/workspace'
HF_HUB_CACHE='/workspace/shared/huggingface/hub'
~~~

`HF_HUB_CACHE` and `HF_DATASETS_CACHE` have independent defaults. Set them explicitly if you want to move them along with `HF_HOME`. The study's run directory, analysis directory, and archive are selected by their CLI arguments.

### Check the GPU and download resources

Run this block from the project folder on either host. The local launcher `scripts/runpod` reads `.env` and invokes `.venv/bin/python` on both hosts. The commands check GPU compatibility, download the pinned model and datasets, and check the local cache.

~~~bash
nvidia-smi
chmod +x scripts/runpod
scripts/runpod -c 'from pathlib import Path; from src.artifacts import read; from src.inference import hardware; print(hardware(read(Path("config/full_study.json"))))'
scripts/runpod scripts/download_resources.py
scripts/runpod scripts/download_resources.py --offline
~~~

Email is optional and off by default. When enabled, the combined runner sends dataset setup emails, inference milestones at 25%, 50%, 75%, and 100%, and a final email after analysis and archive verification. [Email setup, delivery test, and usage](docs/EMAIL_NOTIFICATIONS.md)

## Run the full study with one command

After setup, paste this block **from the project folder on the GPU machine**. This single runner invocation performs preparation, inference, analysis, and archive verification. You can use it as the entire study workflow and skip the individual commands below. For a long remote run, use an SSH session with a terminal multiplexer such as `tmux`.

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

Use these commands in order as an alternative to the one-command workflow. Run each from the same project folder after setup.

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

Run either notebook in **JupyterLab on the GPU host**. On Runpod, open **Connect → Jupyter Lab** under the Pod's HTTP services. On another Linux GPU host, complete the Linux environment setup above, then run `jupyter lab` from the project folder if JupyterLab is installed. Browse to the extracted project's `notebooks/` folder and open the notebook with a Python 3 kernel. Both notebooks use the same experiment CLI as the terminal commands above. [Runpod JupyterLab connection instructions](https://docs.runpod.io/pods/connect-to-a-pod#jupyterlab)

- The [smoke test and validation pilot walkthrough](notebooks/pilot_pipeline_walkthrough.ipynb) starts with a four-evaluation smoke test on two validation questions. In section 5, set `RUN_PILOT = True` to launch the full validation pilot from `config/pilot.json` with 40 questions and 640 evaluations. Each run writes its own analysis, plots, and verified archive.
- The [full-study reproduction notebook](notebooks/full_study_reproduction.ipynb) runs setup and all 24,000 evaluations on 1,500 held-out test questions using `config/full_study.json`. It generates analysis and plots, checks the result counts, and verifies the archive checksum.
