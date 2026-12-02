# RUNBOOK — running the ICLR-2025 "Coherent Factuality" code on this workstation

Repository: <https://github.com/maxrubintoles/Conformal_LM_Reasoning>, commit `d864168`
Working copy: `/data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run`
Python env: `~/python-envs/coherent-factuality` (3.12.13)
Local model store: `/data/git/mamintoosi-papers-codes/models/ollama`
Local Ollama binary: `~/ollama-dist/ollama/bin/ollama`

> **No repository source file is modified.** Everything below lives in `run_local/`,
> `logs/`, `data/` and `out/`.

---

## 0. File inventory

| File | Purpose |
|---|---|
| `run_local/run_local_pipeline.sh` | **one-shot**: start server → check model → smoke test → generation |
| `run_local/install_local_ollama.sh` | user-space install of the Ollama server (no sudo) |
| `run_local/copy_model_from_smb.py` | copy an Ollama model (manifest + blobs) from the 4090's Windows share |
| `run_local/local_client.py` | OpenAI client shim: emulates `n>1` sampling, optional per-call timing |
| `run_local/run_gen_calib_local.py` | the repo's generation stage against a local model (chunked + resumable) |
| `run_local/smoke_local_model.py` | answer → subclaims → dependency graph, plus GPU residency and tok/s |
| `run_local/run_conformal_on_local.py` | scoring + conformal stages on a generated file |
| `run_local/report_validate_numbers.py` | numeric tables behind `validate.py`'s two plots |
| `run_local/reproduce.sh` | the model-free stages (paper figures from the authors' annotations) |
| `run_local/probe_*.py` | capability probes (endpoint, model choice, annotation coverage) |

## 1. Environment (already done)

```bash
/data/python-envs/pytorch/bin/python -m venv ~/python-envs/coherent-factuality
~/python-envs/coherent-factuality/bin/pip install -r requirements.txt   # + pysmb
~/python-envs/coherent-factuality/bin/python -c "import openai, datasets, scipy, matplotlib; print('ok')"
```

`/data/python-envs` is read-only for this account, hence the separate venv. The repo
never imports `torch`; the pipeline is CPU-only apart from the model server.

## 2. Ollama server (user space, no sudo)

```bash
# installer archive (1.9 GB) is downloaded to ~/ollama-dist/ollama-linux-amd64.tar.zst
bash run_local/install_local_ollama.sh
# -> extracts to ~/ollama-dist/ollama, starts 127.0.0.1:11434, prints the version
```

Start it manually if needed:

```bash
export OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama
export OLLAMA_HOST=127.0.0.1:11434
setsid nohup ~/ollama-dist/ollama/bin/ollama serve > ~/ollama-dist/serve.log 2>&1 &
curl -s http://127.0.0.1:11434/api/version
```

## 3. Model (copied from the RTX 4090 over SMB, no internet)

The Ollama registry is unreachable from this machine, so the model is copied as an
Ollama store (manifest + content-addressed blobs) - no `ollama pull` needed.

```bash
export SMB_USER='m.amintoosi' SMB_PASSWORD='...'      # credentials are never logged
export OLLAMA_MODELS_LOCAL=/data/git/mamintoosi-papers-codes/models/ollama
~/python-envs/coherent-factuality/bin/python run_local/copy_model_from_smb.py \
    --host 172.21.129.16 --share 'D$' --remote-models ollama/models --model gemma3:27b
```

`gemma3:27b` = 15.8 GB (Q4_K_M). Verify:

```bash
OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama \
  ~/ollama-dist/ollama/bin/ollama list
```

## 4. One-command verification

```bash
bash run_local/verify_repo_runs.sh   # runs generation + conformal stage, prints PASS/FAIL
```

## 4b. Smoke test (repository functions, local GPU model)

```bash
bash run_local/run_local_pipeline.sh            # NUM_PROBLEMS=1 by default
```

or step by step:

```bash
export LOCAL_OPENAI_BASE_URL=http://127.0.0.1:11434/v1 LOCAL_MODEL=gemma3:27b
~/python-envs/coherent-factuality/bin/python run_local/smoke_local_model.py
curl -s http://127.0.0.1:11434/api/ps     # expect size_vram ≈ 17 GB (GPU, not CPU)
```

## 5. Generation stage (the repository's `generate_data`)

```bash
# small: 3 problems, single pass
~/python-envs/coherent-factuality/bin/python run_local/run_gen_calib_local.py \
    --model gemma3:27b --num-problems 3 --prefix MATH_local

# the paper's 50-problem set, resumable in 5-problem parts
NUM_PROBLEMS=50 CHUNK_SIZE=5 PREFIX=MATH_local bash run_local/run_local_pipeline.sh
```

Output: `data/MATH_local_open_subclaims.json` (`data/MATH_local_part*_open_subclaims.json`
while running). Each record: `prompt`, `original-output`, `claims[{subclaim, gpt-score,
manual_annotation}]`, `dep_graph`.

## 6. Human annotation (README steps 2-3, cannot be automated)

* Edit `manual_annotation` per claim: `"1"` if independently factual, `"0"` if not.
* Optionally build a gold coherent ordering: `python -m src.gold_annos <first> <last>`
  (interactive; prints every ancestor-closed ordering and asks Y/N).

## 7. Scoring + conformal stages on the generated file

```bash
# non-LLM scores first (random / baseline / gpt / optimal)
~/python-envs/coherent-factuality/bin/python run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json --add-scores --methods random,baseline,gpt,optimal

# add the model-based frequency score (5 samples x 5 counting calls per problem)
~/python-envs/coherent-factuality/bin/python run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json --add-scores --methods frequency,frequency+gpt

# run the conformal search + risk quantile
~/python-envs/coherent-factuality/bin/python run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json
```

## 8. Paper figures from the authors' archived annotations (works today)

```bash
cp -u data/archive/annotated/MATH_annotations.json data/MATH_annotations.json
echo "MATH_annotations.json" | ~/python-envs/coherent-factuality/bin/python -m src.validate
~/python-envs/coherent-factuality/bin/python run_local/report_validate_numbers.py \
    data/MATH_annotations.json
# -> out/calib_plot.png, out/valid_plot.png, out/validate_numbers.json
```

---

## Small-model alternative (if 27B is too heavy)

Available non-thinking models on the 4090 host (D:\\ollama\\models):
`gemma3:4b`, `qwen3.5:4b`, `qwen2.5-coder:7b`, `llama3.2`, `mistral:7b`.
Only `gemma3:4b` and `qwen3.5:4b` (non-thinking) are known to return strict JSONL
for this repository's `parse_jsonl_output`; `mistral:7b` failed the breakdown stage in
our probes.

```bash
export SMB_USER='m.amintoosi' SMB_PASSWORD='...'
~/python-envs/coherent-factuality/bin/python run_local/copy_model_from_smb.py \
    --host 172.21.129.16 --share 'D$' --remote-models ollama/models --model gemma3:4b
```
Then set `LOCAL_MODEL=gemma3:4b` and `OLLAMA_MODELS` as above. Disk cost ~3 GB instead of 17 GB.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: can only concatenate str (not "list")` in `graphs.py:257` | model followed the `{subclaim:[CLAIM]}` template and emitted lists | already handled by `run_gen_calib_local.py` (`_normalise_subclaim_types`) |
| `n` in a request returns 1 choice | Ollama ignores `n` | use `run_local/local_client.py` (emulates `n` by repeating the call) |
| empty `message.content` from `qwen3.5:*`, `gpt-oss:20b` | thinking models put the answer in a separate `reasoning` field | use a non-thinking model (gemma3, mistral) |
| `prompt_required` prompts in `validate.py` | an unannotated subgraph was reached | only 3 of 1085 subgraphs of the archetype file lack annotations; the default run reaches none |
| slow generation | `api/ps` shows `size_vram: 0` → CPU inference | keep the model on the local GPU and check `/api/ps` |
| out of memory on load | 14 GiB system RAM, 17 GB model | close other processes; the 4b/7b models are safe |

## Measured timings

| Stage | Machine | Time |
|---|---|---|
| `src.validate` on 50 annotated questions | 3090 CPU | ~90 s |
| `report_validate_numbers.py` (3 methods, 10 alphas, 100 resamples) | 3090 CPU | 75 s |
| `gemma3:27b` answer + breakdown, 1 MATH problem | 4090, **CPU** (`vram=0`) | ~9.5 min |
| `gemma3:27b` model copy | LAN / SMB | ~8 MB/s, ~30 min |
| Ollama installer download | GitHub | ~500 KB/s, ~65 min |

## Not reproducible from this repository

* The paper's exact model (`Meta-Llama-3.1-70B-Instruct-Turbo` via Together) needs a paid
  key; a 70B model does not fit in the 24 GB of the RTX 3090.
* FELM: no FELM code or data is shipped in the repository (only `data/archive/misc/*`
  from the forked Mohri & Hashimoto repo). Only the MATH pipeline exists.
* Paper-level numbers on *newly generated* data need the human annotation step.

---

# راهنمای فارسی

## وضعیت فعلی

* محیط پایتون: `~/python-envs/coherent-factuality` (نسخه ۳.۱۲.۱۳) با همه‌ی وابستگی‌های
  `requirements.txt`. چون `/data/python-envs` فقط‌خواندنی است، محیط جدا ساخته شد.
* کد اصلی مخزن **تغییر نکرده** است؛ همه‌ی اسکریپت‌های اجرا در `run_local/` هستند.
* مرحله‌ی آماری مقاله (`src/validate.py`) روی حاشیه‌نویسی‌های انسانی خود نویسندگان اجرا شد
  و `out/calib_plot.png` و `out/valid_plot.png` تولید شد.
* مدل `gemma3:27b` (۱۵.۸ گیگابایت) از ویندوز ۴۰۹۰ روی شبکه‌ی محلی (SMB) کپی می‌شود و
  سرور Ollama هم به‌صورت کاربری (بدون sudo) نصب می‌شود.

## دستورهای اجرا (به ترتیب)

```bash
cd /data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run

# ۱) نصب سرور Ollama در فضای کاربر
bash run_local/install_local_ollama.sh

# ۲) اجرای کل زنجیره روی GPU همین سیستم (پیش‌فرض: یک مسئله)
NUM_PROBLEMS=1 bash run_local/run_local_pipeline.sh

# ۳) اجرای ۵۰ مسئله‌ی مقاله، تکه‌تکه و قابل ادامه
NUM_PROBLEMS=50 CHUNK_SIZE=5 PREFIX=MATH_local bash run_local/run_local_pipeline.sh

# ۴) پس از حاشیه‌نویسی انسانی: امتیازها و مراحل کانفورمال
~/python-envs/coherent-factuality/bin/python run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json --add-scores \
    --methods random,baseline,gpt,optimal
~/python-envs/coherent-factuality/bin/python run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json --add-scores \
    --methods frequency,frequency+gpt
~/python-envs/coherent-factuality/bin/python run_local/run_conformal_on_local.py \
    --file data/MATH_local_open_subclaims.json

# ۵) بازتولید شکل‌های مقاله از حاشیه‌نویسی نویسندگان
echo "MATH_annotations.json" | ~/python-envs/coherent-factuality/bin/python -m src.validate
```

## نکات مهم

* پارامتر `n` در API سازگار با OpenAI اولاما نادیده گرفته می‌شود؛ لایه‌ی
  `run_local/local_client.py` آن را با تکرار فراخوانی شبیه‌سازی می‌کند (روش علمی تغییر نمی‌کند).
* مدل‌های «thinking» (`qwen3.5`، `gpt-oss`) خروجی را در فیلد `reasoning` می‌گذارند و
  `message.content` خالی برمی‌گردد؛ برای این کد مناسب نیستند.
* مرحله‌ی حاشیه‌نویسی (مراحل ۲ و ۳ README) انسانی است و خودکار نمی‌شود؛ هیچ حاشیه‌نویسی‌ای
  جعل نشده است.
* بخش FELM در مخزن کد یا داده‌ای ندارد و قابل اجرا نیست.
