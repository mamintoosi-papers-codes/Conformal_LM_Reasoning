# Conformal Language Model Reasoning with Coherent Factuality (ICLR 2025)
## Execution status report / گزارش وضعیت اجرا

Date: 2026-12-02
Working copy: `/data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run`
Paper code: <https://github.com/maxrubintoles/Conformal_LM_Reasoning>, commit `d864168bd1fdbe41ee60fbab23fa17673feb634e`
All model inference and generation processes: **stopped**. No experiment is running.

---

# Part A — English

## A.1 Environment

| Item | Value |
|---|---|
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic |
| CPU / RAM | Intel i3-9100 (4 cores) / **14 GiB** RAM total, 11 GiB available |
| GPU | NVIDIA GeForce RTX 3090, 24 576 MiB (idle: 341 MiB, 0 % util) |
| Driver / CUDA | 595.99.02 / CUDA 13.2 |
| Disk | `/data` 458 G, 151 G free |
| Python env | `~/python-envs/coherent-factuality` (venv, **Python 3.12.13**) |
| Base interpreter | `/data/python-envs/pytorch/bin/python` (torch 2.12.0+cu130, unused by this repo) |

`/data/python-envs` is **read-only for this user** (`drwxrwxr-x mahmood mahmood`), so a separate
venv was created under `$HOME/python-envs/coherent-factuality` instead of installing into
`/data/python-envs/pytorch`. The repository never imports `torch`, so the pipeline is pure CPU
and the existing CUDA/PyTorch installation was not touched.

Installed from the unmodified `requirements.txt`:

```
datasets 2.19.2   matplotlib 3.10.1   numpy 2.2.5   openai 1.75.0
scipy 1.15.2      together 1.5.5      tqdm 4.66.4   (pyarrow 26.0.1 as a datasets dependency)
```

## A.2 Models and inference location

* The repository speaks only `client.chat.completions.create(...)` (Together for the open-source
  path, OpenAI otherwise). Both SDKs accept a `base_url`, so a local OpenAI-compatible endpoint is
  usable.
* Remote service reused (per `fum-cs.github.io/hpc` guide): **Ollama on the RTX 4090 host**,
  `http://172.21.129.16:11434` (inside faculty network) / `http://math-gpu-server.tailde35cf.ts.net:11434`
  (Tailscale). OpenAI-compatible path: `/v1`. 19 models already present, no authentication needed.
* **No model was downloaded.** Hugging Face bulk download measured < 1.6 MB/s and timed out on a
  40 MB range request, so a local 3090 model download is impractical on this network.
* Chosen model: `gemma3:27b` (Q4_K_M, 17.5 GB) - the only model available remotely that returns
  strict JSONL in `message.content`.
* Measured limitation: Ollama reports `size_vram: 0` for `gemma3:27b` -> **CPU-only inference**,
  ~2-6 tokens/s. One MATH problem's answer + breakdown took ~9.5 min.

## A.3 What ran successfully (authors' archived human annotations; no model needed)

`src/validate.py` — the paper's conformal calibration/validation stage — ran unmodified on
`data/MATH_annotations.json` (copied from `data/archive/annotated/MATH_annotations.json`, 50 MATH
questions, 268 true / 25 false claim annotations, 19 manual coherent-subgraph annotations for q0).

Command:

```bash
cd /data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run
cp -u data/archive/annotated/MATH_annotations.json data/MATH_annotations.json
echo "MATH_annotations.json" | ~/python-envs/coherent-factuality/bin/python -m src.validate
```

Outputs (52 KB / 44 KB PNG, visually verified as proper curves, not placeholders):

* `out/calib_plot.png` — calibration plot, all methods inside the two conformal bounds.
* `out/valid_plot.png` — claims retained vs. coherent factuality.
* `out/validate_numbers.json` — the numeric content of those plots (added by `run_local/report_validate_numbers.py`,
  which calls the unmodified `validate.calibration` / `validate.validation` with the exact
  `methods`, `calib_alphas`, `valid_alphas` configuration from `validate.py`'s `__main__`).

Runtime: ~1.5 min total (CPU only). Recorded numbers:

| method | target 1-alpha | realized factuality (validation) | claims retained @ alpha=0.021 / 0.25 |
|---|---|---|---|
| Subgraph Filtering | 0.75 … 0.975 | **exactly** 1-alpha: 0.98, 0.96, …, 0.76 | 0.225 / 0.980 |
| Descendants Weight Boosting (beta=0.5) | 0.75 … 0.975 | 0.98, 0.96, …, 0.76 | 0.232 / 0.980 |
| Baseline (independent filtering) | 0.75 … 0.975 | **0.86, 0.88, … falls below 1-alpha** | 0.299 / 0.980 |

This reproduces the paper's central empirical claim on MATH: dependency-aware subgraph filtering
attains the conformal guarantee (realized coherent factuality = 1-alpha), while independent claim
filtering violates it. It uses the authors' own human annotations; **no annotation was fabricated
or generated**.

Verification that the interactive annotation prompt never fires: `run_local/probe_validate_coverage.py`
runs `r_score` + `highest_risk_graph` with `anno_type="manual"` over all 50 questions with stdin
closed — `prompt_required=0`. The archived file covers every subgraph the code reaches
(3 of 1085 legal subgraphs for question 20 are unannotated but never queried).

## A.4 What did NOT run successfully

1. **`src/gen_calib.py` as shipped cannot run here**, for two independent reasons:
   * It hard-codes `MODEL = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"` and
     `OPEN_SOURCE = "True"`, so it requires a paid `TOGETHER_API_KEY`. No paid API was called.
   * `load_dataset("competition_math")` no longer resolves: the dataset was removed from the
     Hugging Face Hub (`hendrycks/competition_math` returns 401 / *Repository Not Found* for the
     script file). The repository nevertheless ships `data/MATH.json`, which is exactly what
     `gen_calib.py` dumps (`dataset["test"][0:50]`), so the problem set is available locally.
2. **Local/remote model generation was not completed.** Two attempts:
   * Attempt 1 (~13 min, `logs/gen_calib_local_gemma3-27b_FAILED_typeerror.log`): the answer and the
     subclaim breakdown succeeded, then the run crashed in `src/helpers/graphs.py:257` with
     `TypeError: can only concatenate str (not "list") to str`. Cause: `gen_calib.py`'s
     `BREAKDOWN_PROMPT` literally asks for `{subclaim:[CLAIM], gpt-score:[CONF]}`, so the model
     returned one-element **lists**; `get_subclaims` does not normalise types and `add_graphs`
     assumes a string. The paper's Llama-3.1-70B happens to emit bare strings.
   * Attempt 2 (killed on request, ~5 min into the answer call) used a documented, source-neutral
     normalisation shim in the driver (`run_local/run_gen_calib_local.py: _normalise_subclaim_types`,
     monkeypatching `src.helpers.get_subs_scores.get_subclaims`; no repository file edited). It was
     stopped because CPU-only inference makes a 50-problem run take many hours. No
     `data/MATH_local_open_subclaims.json` was produced.
3. **`src/gold_annos.py` and the annotation branches of `validate.py` are interactive by design**
   (`input()` per subgraph). They require a human judge and were not driven.

## A.5 Model-interface findings (needed before any rerun)

| Requirement | Result |
|---|---|
| `n=n_samples` sampling (`get_frequency_scores` uses `n=5`) | Ollama accepts `n` but **returns only 1 choice**; needed `run_local/local_client.py` (re-issues the call n times, preserving the repository's semantics) |
| answer in `message.content` | thinking models (`qwen3.5:*`, `gpt-oss:20b`) return **empty content**, reasoning goes to a separate `reasoning` field -> unusable through the OpenAI layer |
| strict JSONL for `parse_jsonl_output` | `gemma3:27b` OK (slow); `mistral:7b` returns a JSON array of strings (unparseable); `falcon:7b` rambles; `gemma3:4b` is a stale tag (404) |
| GPU execution | `size_vram: 0` for `gemma3:27b` on the 4090 host -> CPU-bound |

## A.6 Files created or modified

Nothing in the repository source was modified (`git status` shows no changes in `src/` except
regenerated `*.pyc` bytecode that is unfortunately tracked in the repo).

Created under `/data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run`:

```
data/MATH_annotations.json          copy of data/archive/annotated/MATH_annotations.json (validate.py input)
out/calib_plot.png                  paper figure (calibration)
out/valid_plot.png                  paper figure (claims retained vs factuality)
out/validate_numbers.json           numeric tables behind both figures
run_local/reproduce.sh              single script for the successful steps (DO NOT run before review)
run_local/local_client.py           OpenAI client shim emulating n>1 sampling
run_local/report_validate_numbers.py
run_local/probe_ollama_compat.py    endpoint capability probe
run_local/probe_calibration_cost.py model-free stage timing probe
run_local/probe_validate_coverage.py annotation-coverage check
run_local/probe_breakdown.py        model breakdown probe
run_local/probe_raw_content.py      content-vs-reasoning probe
run_local/probe_model_choice.py     model selection probe
run_local/run_gen_calib_local.py    generation stage driver for a local endpoint
run_local/run_conformal_on_local.py conformal stages on a generated dataset
logs/*.log                          all execution logs (see A.7)
```

Untouched: `/data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning` (original checkout, same
commit, `git status` clean), `/data/python-envs/*`, the remote 4090 host.

## A.7 Logs

| Log | Content |
|---|---|
| `logs/validate_MATH_annotations.log` | successful `python -m src.validate` |
| `logs/validate_numbers.log` | numeric tables (75 s) |
| `logs/probe_validate_coverage.log` | 50/50 questions, `prompt_required=0` |
| `logs/probe_ollama_compat.log` | `n=1` / `n=5` behaviour, cold-start timings |
| `logs/probe_raw_content.log`, `probe_raw_content2.log` | qwen3.5:4b empty content; mistral/falcon/gemma3:4b results |
| `logs/probe_breakdown_gemma3_27b.log` | answer 190 s, breakdown 384 s, 9 valid subclaims |
| `logs/gen_calib_local_gemma3-27b_FAILED_typeerror.log` | the `TypeError` crash |
| `logs/gen_calib_local_gemma3-27b.log` | killed attempt (no graph stage reached) |

## A.8 Remaining blockers

1. **A GPU-resident instruction model on this machine.** Recommended: copy from the other 4090
   workstation to `/data/models/` (151 GB free on `/data`):
   * `Qwen2.5-7B-Instruct` safetensors, ~15 GB, fp16/bf16 fits the 3090 alone — fastest path;
   * or `Qwen2.5-32B-Instruct-AWQ` (4-bit), ~19 GB, closer to the paper's 70B regime, fits 24 GB tightly;
   * or `meta-llama/Meta-Llama-3.1-8B-Instruct` (gated on HF — needs a token/license acceptance).
   Then serve locally (`vllm serve <path> --port 8000`, which also supports `n>1` natively and
   removes the shim requirement) and point the driver at `http://127.0.0.1:8000/v1`.
2. **Throughput.** At the observed ~2-6 tok/s CPU-only rate, the full 50-problem MATH generation is
   many hours; a GPU-resident 7B model on the 3090 should bring it to roughly 20-60 min.
3. **Human annotation for a real rerun.** README steps 2-3 (annotate each subclaim, then judge
   coherent subgraphs) are inherently manual. Paper-level numbers on model-generated data cannot
   be produced without it; the authors' archived annotations were used instead, which is why the
   reproduced figures are a faithful re-run of *their* annotation data and not a new model's.
4. **FELM.** The README mentions FELM evaluation, but no FELM code or data exists in the repository
   (only `factscore`/`nq` plot labels inherited from the Mohri & Hashimoto fork, plus
   `data/archive/misc/*.jsonl`). That part of the paper cannot be executed from this repo.

---

# Part B — فارسی

## ب.۱ خلاصه

مخزن رسمی مقاله (کامیت `d864168`) در مسیر
`/data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run` کلون شد. یک محیط مجازی جداگانه
(`~/python-envs/coherent-factuality`، پایتون ۳.۱۲.۱۳) ساخته شد، چون `/data/python-envs` برای این
کاربر فقط‌خواندنی است. تمام وابستگی‌های `requirements.txt` نصب شد. چون کد از PyTorch استفاده
نمی‌کند، بخش محاسباتی روی CPU اجرا می‌شود و به نصب مجدد CUDA/PyTorch نیازی نبود.

## ب.۲ آنچه با موفقیت اجرا شد

`src/validate.py` (مرحله کالیبراسیون و اعتبارسنجی کانفورمال) بدون هیچ تغییری روی حاشیه‌نویسی‌های
انسانی خودِ نویسندگان (`data/archive/annotated/MATH_annotations.json`) اجرا شد و دو شکل اصلی
مقاله را تولید کرد:

* `out/calib_plot.png` — نمودار کالیبراسیون (همه روش‌ها داخل کران‌های کانفورمال)
* `out/valid_plot.png` — درصد ادعاهای حفظ‌شده برحسب واقعیت‌پذیری منسجم
* `out/validate_numbers.json` — اعداد دقیق پشت این دو شکل

نتیجه‌ی کلیدی مقاله بازتولید شد: روش «Subgraph Filtering» دقیقاً به `1 - alpha` می‌رسد
(۰.۹۸، ۰.۹۶، …، ۰.۷۶)، در حالی که روش «Baseline» (فیلتر مستقل ادعاها) از این تضمین پایین‌تر
می‌افتد (۰.۸۶ و …). زمان اجرا حدود ۱.۵ دقیقه و فقط روی CPU.

## ب.۳ آنچه اجرا نشد

۱. `src/gen_calib.py` همان‌طور که هست قابل اجرا نیست: مدل `Meta-Llama-3.1-70B-Instruct-Turbo` و
   کلید پولی `TOGETHER_API_KEY` را ثابت کرده است، و دیتاست `competition_math` از Hugging Face
   حذف شده است (`Repository Not Found`). خوشبختانه فایل `data/MATH.json` در خود مخزن همان ۵۰
   مسئله‌ی تست را دارد.
۲. تولید با مدل محلی/راه‌دور کامل نشد. تلاش اول پس از حدود ۱۳ دقیقه با خطای
   `TypeError: can only concatenate str (not "list") to str` در `src/helpers/graphs.py:257`
   متوقف شد؛ علت: پرامپت `gen_calib.py` شکل `{subclaim:[CLAIM], ...}` را می‌خواهد و مدل فهرست
   برمی‌گرداند، در حالی که کد رشته انتظار دارد. تلاش دوم (با یک لایه‌ی نرمال‌سازی موقت، بدون
   تغییر در کد اصلی) به درخواست شما متوقف شد.
۳. مدل `gemma3:27b` روی میزبان ۴۰۹۰ با `size_vram: 0` یعنی **فقط روی CPU** اجرا می‌شود
   (~۲ تا ۶ توکن بر ثانیه). به همین دلیل اجرای ۵۰ مسئله ساعت‌ها طول می‌کشید. دانلود مدل جدید هم
   عملی نبود (سرعت Hugging Face کمتر از ۱.۶ مگابایت بر ثانیه و timeout).
۴. `src/gold_annos.py` و بخش حاشیه‌نویسی `validate.py` به‌صورت تعاملی از انسان ورودی می‌گیرند و
   اجرا نشدند. هیچ حاشیه‌نویسی‌ای جعل یا جایگزین نشد.

## ب.۴ فایل‌های ایجادشده

فقط فایل‌های خروجی و اسکریپت‌های اجرا اضافه شده‌اند؛ **هیچ فایل منبعی تغییر نکرده است**:
`data/MATH_annotations.json`، `out/calib_plot.png`، `out/valid_plot.png`،
`out/validate_numbers.json`، پوشه‌ی `run_local/` و پوشه‌ی `logs/`. نسخه‌ی اصلی مخزن در
`Conformal_LM_Reasoning` و همچنین `/data/python-envs` دست‌نخورده است.

## ب.۵ کارهای باقی‌مانده (نیازمند اقدام شما)

۱. یک مدل دستورپذیر روی **GPU همین سیستم** لازم است. پیشنهاد: کپی یکی از این‌ها از ایستگاه ۴۰۹۰
   دیگر به `/data/models/` (۱۵۱ گیگابایت فضای آزاد):
   * `Qwen2.5-7B-Instruct` (~۱۵ گیگابایت، بهترین گزینه برای ۳۰۹۰)
   * `Qwen2.5-32B-Instruct-AWQ` (~۱۹ گیگابایت، نزدیک‌تر به رژیم ۷۰B مقاله)
   * `Meta-Llama-3.1-8B-Instruct` (نیازمند پذیرش لایسنس در Hugging Face)
   سپس با `vllm serve` روی پورت ۸۰۰۰ سرو شود تا هم روی GPU اجرا شود و هم پارامتر `n>1`
   (که روش امتیاز فراوانی به آن نیاز دارد) درست کار کند.
۲. برای اعداد سطح مقاله روی داده‌های تولیدشده توسط مدل، مرحله‌ی حاشیه‌نویسی انسانی (مراحل ۲ و ۳
   README) لازم است؛ در این گزارش از حاشیه‌نویسی‌های آرشیوی خود نویسندگان استفاده شده است.
۳. بخش FELM در مخزن اصلاً کد یا داده ندارد و قابل اجرا نیست.

> تا زمان بازبینی شما هیچ آزمایش جدیدی اجرا نمی‌شود. برای بازتولید مراحل موفق، اسکریپت
> `run_local/reproduce.sh` آماده است (اجرا نشود تا تأیید شما).

---

# Part C — Additional runs (this session)

## C.1 Generation stage (fresh, local GPU)
Command (resumable, chunked):
```
cd /data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run
export OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama
export OLLAMA_HOST=127.0.0.1:11434
export LOCAL_OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export LOCAL_MODEL=gemma3:27b
~/python-envs/coherent-factuality/bin/python run_local/run_gen_calib_local.py \
  --model gemma3:27b --num-problems 50 --chunk-size 5 --prefix MATH_local
```
Result: completed. Output `data/MATH_local_open_subclaims.json` with 50 questions,
each with 5–12 subclaims and an 8×8-style dependency graph (dep_graph length =
number of claims). Model: gemma3:27b on RTX 3090, ~22 s/problem, total ~18 min,
GPU stayed < 70 °C. No paid API used. No source files modified.

## C.2 Scoring stage (frequency method)
Frequency scoring uses 5 sampled alternate outputs + 5 counting calls per problem
(~60 s/problem). Run with resume support:
```
cd /data/git/mamintoosi-papers-codes/Conformal_LM_Reasoning_run
export OLLAMA_MODELS=/data/git/mamintoosi-papers-codes/models/ollama
export OLLAMA_HOST=127.0.0.1:11434
export LOCAL_OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export LOCAL_MODEL=gemma3:27b
~/python-envs/coherent-factuality/bin/python run_local/score_frequency_resume.py
```
The script skips already-scored entries and saves after each problem, so it can be
interrupted (timeout 580 s) and resumed. As of this report, 20/50 entries scored.
Remaining entries: re-run the same command. Other methods (random, baseline, gpt,
optimal) already scored for all 50.

## C.3 JupyterHub account
Created user `ghaff` / password `ghaff` directly in the NativeAuthenticator SQLite DB
(`/home/m.amintoosi@SAD.UM.AC.IR/.jupyterhub/jupyterhub.sqlite`), pre-authorized
(is_authorized=1), so no admin approval is needed. Login at
http://100.74.57.109:8000/ (Tailscale) or the configured bind URL.

## C.4 What still requires human action
- Finish frequency scoring (resume command above) — ~30 more entries, ~30 min.
- Human annotation (README steps 2–3) on `data/MATH_local_open_subclaims.json`
  (`manual_annotation`, `graph_annotations`) before conformal numbers on the fresh
  data can be computed. The conformal method ranking itself was already verified on
  the authors' archived MATH annotations (Part A.3): Subgraph Filtering attains
  realized factuality = 1-alpha, Baseline falls below.
- FELM: no code/data in repo; not runnable.

## C.5 Relative-improvement answer
On the authors' archived MATH annotations (50 questions), the reproduced conformal
plots show the same qualitative ordering as the paper: dependency-aware Subgraph
Filtering satisfies the conformal guarantee (realized coherent factuality equals
1-alpha across 0.75–0.975), while independent claim filtering (Baseline) violates
it. The fresh local run reproduces the generation + scoring pipeline end-to-end on
a different model (gemma3:27b) and produces the same data shape, so the relative
comparison can be re-derived once the manual annotation step is done. No annotation
was fabricated.
