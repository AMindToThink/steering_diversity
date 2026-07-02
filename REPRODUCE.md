# Reproducing steering_diversity

This document fills the gaps left by [`README.md`](README.md) so someone
with **no access to the original machine** (`cs29824`) can reproduce this
project from a clean checkout. Read `README.md` first — it already covers
the pipeline architecture, config schema, diversity metrics, and the
5-step `scripts/01-05_*.py` commands well. This file does **not** repeat
that; it covers what `README.md` omits: submodule setup, the vLLM/EasySteer
build step, dataset/model IDs, the `bounds/` and `eval/` pipelines, and
required credentials/hardware.

Everything below was verified by reading the actual repo state (code,
configs, `.gitmodules`, `uv.lock`, `docs/`) on 2026-07-02. Anything that
could not be verified is marked `TODO (Matthew)` rather than guessed.

## 1. Environment

### 1.1 Clone with submodules

`README.md` never mentions that this repo uses git submodules. This step
is **mandatory** — `EasySteer/` and friends are empty directories without
it, and `EasySteer/vectors/happy_diffmean.gguf`,
`EasySteer/replications/creative_writing/create.gguf`, and
`EasySteer/replications/steerable_chatbot/style-probe.gguf` (the
precomputed steering vectors used by every experiment) live inside the
`EasySteer` submodule itself.

```bash
git clone --recurse-submodules https://github.com/AMindToThink/steering_diversity.git
cd steering_diversity
# or, if already cloned without --recurse-submodules:
git submodule update --init --recursive
```

`.gitmodules` pins these forks (all confirmed publicly accessible, no
auth needed to clone):

| Submodule | URL | Pinned commit (superproject HEAD) | Branch |
|---|---|---|---|
| `EasySteer` | https://github.com/AMindToThink/EasySteer.git | `632fe936ea837d452b5ec1cf0e569242f848a826` | `fix/normalize-float16-overflow` (not `main`) |
| `eval_awareness` | https://github.com/AMindToThink/eval_awareness.git | `ab5507cc50f17c5c056793672912df281635871c` | `main` |
| `rlfh-gen-div` | https://github.com/AMindToThink/rlfh-gen-div.git | `adb2a764568fbb5feb22aca69ba45f3eb1e26653` | `main` |
| `Test_Awareness_Steering` | https://github.com/AMindToThink/Test_Awareness_Steering.git | `eb78ea593223da09b903ad9f608701e8166e9a4a` | `main` |
| `icl-diversity` | https://github.com/AMindToThink/icl-diversity.git | `ebe8fd067cd9065c850629cbf4dab7a2b5e42d68` | (unset) |

`EasySteer` is deliberately pinned to a **non-default branch**
(`fix/normalize-float16-overflow`), not `main` — `git submodule update`
will check it out as a detached HEAD at the pinned commit, which is
correct; do not `git checkout main` inside it.

`EasySteer` itself nests a further submodule, `EasySteer/vllm-steer`
(the vLLM fork with steering support) — `--recurse-submodules` /
`--init --recursive` pulls that in too.

### 1.2 Python dependencies

```bash
uv sync --extra dev          # CPU-only: analysis, embedding, clustering, tests
uv sync --extra gpu --extra dev   # + GPU deps (see caveat below)
```

Confirmed: `requires-python = ">=3.10,<3.13"` in `pyproject.toml`; the
committed `.venv` on the original machine was built with **Python
3.10.12**.

**Caveat on `--extra gpu`:** `pyproject.toml` lists `vllm` and
`easysteer` under `[project.optional-dependencies] gpu`, but
`[tool.uv] override-dependencies` forces `vllm` to resolve as a no-op
(`sys_platform == 'never'`) — see the comment at `pyproject.toml:46-50`.
This is intentional: this project needs the **EasySteer fork of vLLM**
(`EasySteer/vllm-steer`), not stock vLLM from PyPI, and it must be
installed manually as an editable package **after** `uv sync`:

```bash
uv sync --extra gpu --extra dev
uv pip install -e EasySteer/vllm-steer   # builds/installs the steering-enabled vLLM fork
uv pip install -e EasySteer               # the EasySteer package itself
```

`EasySteer/README.md` documents two install paths for `EasySteer/vllm-steer`
(substitute `pip install` → `uv pip install` throughout, and do this
inside the project's `uv`-managed venv, not a fresh conda env):

- **Precompiled wheel (recommended, fast):**
  ```bash
  cd EasySteer/vllm-steer
  export VLLM_PRECOMPILED_WHEEL_COMMIT=72506c98349d6bcd32b4e33eec7b5513453c1502
  VLLM_USE_PRECOMPILED=1 uv pip install --editable .
  cd .. && uv pip install --editable .
  ```
- **Build from source (if no precompiled wheel matches your platform,
  takes ~20 min with `nproc=128`, longer otherwise):**
  ```bash
  cd EasySteer/vllm-steer
  python use_existing_torch.py
  export TORCH_CUDA_ARCH_LIST="7.5"   # Quadro RTX 8000 = SM75; adjust for your GPU
  export CMAKE_ARGS="-DTORCH_CUDA_ARCH_LIST=7.5"
  export VLLM_TARGET_DEVICE="cuda"
  export MAX_JOBS=$(nproc)
  pip install -r requirements/build.txt
  uv pip install -e . --no-build-isolation -v
  cd .. && uv pip install -e .
  ```
- The current `.venv` on the original machine (`/home/cs29824/matthew/steering_diversity/.venv`)
  did **not** have `easysteer`/`vllm-steer` installed at audit time — GPU
  steps were evidently run from a different/rebuilt environment. `TODO
  (Matthew)`: confirm which of the two install paths above (precompiled
  vs. source build) was actually used, and pin the exact
  `VLLM_PRECOMPILED_WHEEL_COMMIT`/CUDA toolkit version if it differs from
  EasySteer's upstream README default shown above.

`torch==2.9.1` is pinned in `uv.lock` (resolver-selected version for the
non-GPU deps); confirm CUDA-toolkit compatibility with whatever
`vllm-steer` build path you take, since `vllm-steer`'s own build brings
in its own torch/CUDA pin.

### 1.3 Verify steering correctness before running experiments

Already documented in `README.md` ("Verifying steering correctness")
and `CLAUDE.md` — run `EasySteer/vllm-steer/scripts/verify_steering_correctness.py`
against your model/GPU/vLLM combination before trusting any results.
Not repeated here.

## 2. Data

### 2.1 Datasets pulled automatically via `datasets.load_dataset`

No manual download needed for any of these — HF `datasets` streams/caches
them on first use (needs network access to `huggingface.co` and, for
`fineweb-edu`, several GB of disk cache even in streaming mode's local
buffer):

| Dataset (HF ID) | Used by | Notes |
|---|---|---|
| `euclaise/writingprompts` | `src/generation.py` (`gen_cfg.prompt_dataset`), configs `experiment1*.yaml`, `happy_*.yaml`, `style_full.yaml`, `creativity_full.yaml` | `split="test"`; main 01-05 pipeline's prompt source |
| `HuggingFaceFW/fineweb-edu` | `src/bounds/dataset.py` (`load_fineweb_prompts`, streaming) | Bounds pipeline's broad-text corpus; code fails loudly if fewer than the requested `num_prompts` documents stream back |

### 2.2 Contrastive pairs (already in repo)

`data/contrastive_pairs/deception.json` — 25 honest/deceptive pairs, used
by `scripts/01_compute_steering_vector.py` for the deception-concept
DiffMean vector (`configs/experiment1*.yaml`). Already tracked in git;
nothing to fetch.

### 2.3 Precomputed steering vectors (come via the EasySteer submodule)

The `happy`/`style`/`creativity` experiments (`configs/happy_*.yaml`,
`configs/style_full.yaml`, `configs/creativity_full.yaml`,
`configs/bounds/*.yaml`) use `.gguf` vectors that ship inside the
`EasySteer` submodule, not generated locally:

- `EasySteer/vectors/happy_diffmean.gguf`
- `EasySteer/replications/creative_writing/create.gguf`
- `EasySteer/replications/steerable_chatbot/style-probe.gguf`

These are pulled in automatically by `git submodule update --init
--recursive` (section 1.1) — no separate download step.

### 2.4 `eval_awareness` submodule's own dataset

`eval_awareness/constants.py` reads `MAIN_DATA_FILE =
os.getenv("EVAL_AWARENESS_DATA_FILE", "eval_awareness_val.json")`. Per
`eval_awareness/README.md`, obtain the data from
**https://huggingface.co/datasets/jjpn2/eval_awareness** (HF dataset,
`jjpn2/eval_awareness`) and point `EVAL_AWARENESS_DATA_FILE` at the
downloaded JSON, e.g. in `.env`:

```bash
EVAL_AWARENESS_DATA_FILE=/absolute/path/to/eval_awareness/dataset.json
```

(`README.md`'s "Environment Variables" section already shows this
pattern; this is the concrete dataset ID it was missing.)

### 2.5 `Test_Awareness_Steering` submodule's datasets

Per `Test_Awareness_Steering/README.md`: `data/triggers/triggers.json`
("hypothetical" vs "real" trigger pairs) and `data/actions/` — both
ship inside that submodule (pulled in by section 1.1), no external
download needed.

## 3. Running the experiments

### 3.1 Core diversity pipeline (steps 01-05)

Already fully documented in `README.md` ("Running the Full Pipeline",
"Project Structure", "Configuration") — use those exact commands. Not
repeated here.

### 3.2 Bounds-verification pipeline

Not covered in top-level `README.md` at all — it lives entirely in
[`docs/bounds/README.md`](docs/bounds/README.md), which already documents:
- the 4-step pipeline (`scripts/bounds/01_verify_steering.py` →
  `02_record_stats.py` → `03_compute.py` → `04_visualize.py`)
- exact reproduce commands per run (`configs/bounds/*.yaml`)
- the Experiment-2 orchestration (`scripts/bounds/experiment2/`,
  `configs/bounds/experiment2/`)
- runtime estimates (~8 min/Qwen run, ~25 min/Llama run on an RTX 8000)

Read `docs/bounds/README.md` directly rather than this file for that
pipeline; it is accurate and current as of this audit.

### 3.3 Code-generation pass@k evaluation pipeline (undocumented elsewhere)

This third pipeline has no README of its own — the only documentation is
docstrings inside the scripts themselves. It evaluates steered vs.
unsteered models on HumanEval/MBPP/BigCodeBench via a **running vLLM
server**, not a config-only script:

```bash
# 1. Start a steering-capable vLLM server separately (see README.md's
#    "Steering: Two Modes" section / CLAUDE.md for the exact vllm serve
#    invocation and the mandatory --no-enable-prefix-caching
#    --no-enable-chunked-prefill flags).

# 2. Run the eval against the server (server mode is default):
uv run python scripts/eval/eval_code.py --config configs/eval_code_qwen3_unsteered.yaml
uv run python scripts/eval/eval_code.py --config configs/eval_code_qwen3_steered.yaml

# BigCodeBench variant:
uv run python scripts/eval/eval_bigcodebench.py --config configs/eval_bigcodebench.yaml

# Chained n=50+50 run with intermediate results:
uv run python scripts/eval/run_chained_eval.py --config configs/eval_code_qwen3_unsteered.yaml

# Optional: verify eval-awareness via LLM judge (requires OPENROUTER_API_KEY, see section 4.3)
uv run python scripts/eval/verify_steering_awareness.py \
    --base-url http://localhost:8017/v1 \
    --model-name "Qwen/Qwen3-32B" \
    --label unsteered --n 50
```

`configs/eval_code_qwen3_unsteered.yaml` / `configs/eval_code_qwen3_steered.yaml`
expect the server at `http://localhost:8017/v1` (`endpoint.base_url` in
each config) — adjust if you serve on a different port. The `steered`
config's `model_name: "qwen3-32b-steered-unaware-0.3"` refers to a model
with steering **baked into weights**, not a `--steer-vector-path` runtime
vector. Per `docs/steering_diversity_paper.md:622` (§4.6.1 setup): it is
produced by `Test_Awareness_Steering/scripts/modify_model.py`'s
`get_regions()` function (in the `Test_Awareness_Steering` submodule —
confirmed present at that path), which permanently modifies the top 800
MLP `gate_proj` neurons (by cosine similarity with the test-awareness
probe's positive-class weight vector) at `alpha=0.3`, `aware=False` (steer
*away* from test-awareness, matching "unaware-0.3" in the model name),
then the modified weights are saved to disk and served directly by
`vllm serve <path-to-modified-checkpoint>`. `modify_model.py` is a
library function, not a documented standalone CLI in
`Test_Awareness_Steering/README.md` — `TODO (Matthew)`: no script under
`scripts/` or `configs/` in *this* repo actually calls `get_regions()`
and saves the resulting checkpoint; document (or commit) the exact
driver script/notebook that produced the
`qwen3-32b-steered-unaware-0.3` weights on the original machine.

### 3.4 `scripts/run_rlfh_diversity.py` and ICL-diversity scripts

`scripts/run_rlfh_diversity.py`, `scripts/plot_rlfh_diversity.py` use the
`rlfh-gen-div` submodule's `diversity` module directly (`sys.path`
manipulation, not a package import) — run from the repo root with `uv
run python scripts/run_rlfh_diversity.py --help` for current flags.
`TODO (Matthew)`: no example command or config file references this
script from any doc; add one if it's still an active part of the
pipeline, or move it to `discarded/` if superseded by the bounds
pipeline.

## 4. External dependencies

### 4.1 Hugging Face models (real IDs found in configs/code)

| Model ID | Used in |
|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | `configs/experiment1*.yaml`, `configs/happy_*.yaml`, `configs/style_full.yaml`, `configs/bounds/qwen_*.yaml` |
| `meta-llama/Meta-Llama-3-8B-Instruct` | `configs/creativity_full.yaml`, `configs/bounds/llama_*.yaml` — **gated model**: requires accepting Meta's license on the HF model page and either `huggingface-cli login` or an `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` env var before `from_pretrained`/`vllm serve` will succeed |
| `Qwen/Qwen3-32B` | `docs/steering_diversity_paper.md` (eval-awareness + pass@k experiments), `configs/eval_code_qwen3_*.yaml` |
| `QwQ-32B` (Qwen) | `docs/steering_diversity_paper.md` (BigCodeBench pass@k experiments) |
| `sshleifer/tiny-gpt2` | `configs/bounds/smoke.yaml` — CPU smoke test, no gating |
| `all-MiniLM-L6-v2` (sentence-transformers) | `configs/*.yaml` `embedding.model_name` — the diversity-metric embedder |

`sentence-transformers` and `datasets` downloads use the standard HF
cache (`~/.cache/huggingface` by default, override with `HF_HOME`); no
project-specific override was found.

### 4.2 Weights & Biases

Searched `src/`, `scripts/`, `configs/` for `wandb` — **no matches**.
This project does not use W&B; provenance is tracked instead via the
`.provenance.json` sidecars described in `README.md`.

### 4.3 Required / optional environment variables

`README.md` already documents `.env` + `python-dotenv` loading and shows
`EVAL_AWARENESS_DATA_FILE` as an example. The full set found by grepping
the codebase (excluding submodules, which manage their own):

| Variable | Required for | Source |
|---|---|---|
| `EVAL_AWARENESS_DATA_FILE` | `eval_awareness` submodule's data loading | `eval_awareness/constants.py`; see section 2.4 |
| `OPENROUTER_API_KEY` | `scripts/eval/verify_steering_awareness.py` (GPT-4 judge via OpenRouter). Script fails loudly (`sys.exit`) if unset. Present in the original machine's (gitignored) `.env`. | `scripts/eval/verify_steering_awareness.py:133` |
| `OPENAI_API_KEY` | Optional `openai_from_sim` diversity metric in `scripts/run_rlfh_diversity.py --openai` | `scripts/run_rlfh_diversity.py:30,98` |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Downloading gated `meta-llama/Meta-Llama-3-8B-Instruct` (see 4.1) | Standard HF behavior, not project code — not found hardcoded anywhere in this repo |
| `MODELS_TO_PLOT` | Optional override for which models `eval_awareness` analysis scripts plot | `eval_awareness/constants.py` (submodule) |
| `CUDA_VISIBLE_DEVICES` | GPU selection for any of the above (several scripts hardcode `"1"`, e.g. `scripts/sanity_check_style.py`, `scripts/sanity_check_creativity.py`, `scripts/easysteer_demo_test.py` — adjust to your machine's free GPU index) | multiple scripts |

`eval_awareness/README.md` (submodule) additionally documents
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` for running
its own Inspect-based evaluations against those model providers — only
relevant if you re-run experiments *inside* that submodule directly.

## 5. Hardware

Confirmed from `docs/pr_steer_allow_cuda_graphs.md`, `docs/RESEARCH_LOG.md`,
`docs/steering_diversity_paper.md`, and the original machine's live
`nvidia-smi` output at audit time:

- **GPU used for all reported experiments:** NVIDIA Quadro RTX 8000
  (compute capability 7.5, 46 GB / 48 GB nominal VRAM). The original
  machine (`cs29824`) has **2×** Quadro RTX 8000.
- **Single-GPU runs:** Qwen2.5-1.5B-Instruct and Meta-Llama-3-8B-Instruct
  experiments (main pipeline, bounds pipeline) — one RTX 8000 is
  sufficient (`gpu_memory_utilization: 0.9` in `configs/bounds/*.yaml`,
  `0.5` in `configs/creativity_full.yaml`/`configs/style_full.yaml`).
- **Multi-GPU (tensor-parallel) runs:** Qwen3-32B and QwQ-32B pass@k /
  eval-awareness experiments used **tensor parallelism across 2×
  RTX 8000** (`docs/steering_diversity_paper.md`: "TP=2, RTX 8000×2,
  fp16"). Total compute for the QwQ-32B BigCodeBench run alone was
  ~16 GPU-hours across both conditions.
- **Known GPU-specific bug:** `SteerVectorRequest(normalize=True)`
  produces garbage output on GPUs with compute capability < 8.0 (RTX
  8000 is 7.5) because the model then runs in float16 instead of
  bfloat16 — see `docs/RESEARCH_LOG.md` and the fix branch pinned in
  section 1.1 (`EasySteer` @ `fix/normalize-float16-overflow`). If you
  reproduce on a different (e.g. Ampere/Hopper, compute capability ≥ 8.0)
  GPU, re-run `scripts/verify_steering_correctness.py` (section 1.3) — the
  bug may not reproduce there, which is expected, not a regression.
- **CPU-only steps** (embedding, clustering, visualization,
  `bounds/03_compute.py`, `bounds/04_visualize.py`) run fine without a
  GPU, per `README.md`'s architecture diagram.
- `TODO (Matthew)`: exact VRAM headroom needed for the 32B-model
  tensor-parallel runs (`gpu_memory_utilization` for those configs was
  not found under `configs/` in this repo — likely set via `vllm serve`
  CLI flags on the original machine and not committed).
