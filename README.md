# MetricLens: AI Model Evaluation & Metric Analysis Platform

MetricLens scores the outputs of several models under several metrics and shows where those metrics disagree. It also reports how much the sample size limits what you can conclude.

It is built around the argument in Schaeffer, Miranda & Koyejo (2023), *Are Emergent Abilities of Large Language Models a Mirage?* That paper shows how an all-or-nothing metric such as exact match can make smooth improvement look like a sudden jump. MetricLens puts the same outputs under all-or-nothing and partial-credit metrics side by side. When the jump appears under one kind of metric but not the other, it raises a **Potential Metric-Induced Emergence** warning. That warning is a screening signal, never proof either way.

```
Upload CSV ─► validate ─► score every sample ─► compare models ─► statistics (bootstrap CIs, sample size,
                                                                   trend shapes, metric sensitivity)
                                                       │
                     interactive charts ◄──────────────┤
                     AI analyst + chat (read-only tools)◄┤──► research knowledge base (RAG over the paper)
                     PDF report ◄──────────────────────┘
```

All numbers come from the Python engine. The LLM analyst only reads stored results through tools. It cannot change them, and a check flags any number in its answer that no tool returned.

---

## Quick start (demo in about 2 minutes)

Requirements: **Python 3.11+** (developed on 3.12) and **Node.js 18+** (developed on 24).

```powershell
cd backend
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173. On the dashboard click **Load demo and evaluate**. That loads the built-in demo dataset and runs it through the same pipeline as any upload.

- The first start downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB) and builds the research index (about a minute). The rest of the app works while it builds.
- No LLM key is needed. Without one, a rule-based **offline analyst** writes the analysis from the same tool outputs. It is clearly labelled as offline.
- Interactive API docs are at http://127.0.0.1:8000/docs.

On macOS or Linux the commands are the same. Use `python3` if `python` points to Python 2.

---

## Environment variables

The backend reads environment variables and an optional `backend/.env` file. Copy `backend/.env.example` to `backend/.env` to start. Real environment variables take precedence over the file, and empty values mean "use the default". Keys are only ever read by the backend. The frontend never sees them; it talks to `/api`, which Vite proxies to the backend.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | *(empty)* | `anthropic`, `gemini`, `groq` or `offline`. If empty, the first provider with a key is used (in that order), otherwise offline. |
| `ANTHROPIC_API_KEY` | | Claude API key. Instead of a key you can run `ant auth login` and set `LLM_PROVIDER=anthropic`; the SDK then finds the signed-in credentials. |
| `GEMINI_API_KEY` | | Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) (free tier available). `GOOGLE_API_KEY` also works. |
| `GROQ_API_KEY` | | Groq API key (OpenAI-compatible endpoint). |
| `LLM_MODEL` | `claude-opus-5-5` / `gemini-3.8-flash` / `openai/gpt-oss-120b` | Model override for the selected provider. |
| `LLM_EFFORT` | `medium` | Reasoning effort for Claude and Gemini (`low`, `medium`, `high`). |
| `AGENT_MAX_STEPS` | `6` | Maximum tool-use rounds per agent turn. |
| `DATABASE_URL` | SQLite at `backend/data/metriclens.db` | Any SQLAlchemy URL. For PostgreSQL use `postgresql+psycopg://user:pw@host/db` and `pip install "psycopg[binary]"`. |
| `UPLOAD_DIR`, `REPORTS_DIR`, `CHROMA_DIR` | under `backend/data/` | Where uploads, PDF reports and the vector index are stored. |
| `MAX_UPLOAD_MB` | `10` | Upload size limit. |
| `MAX_ROWS` | `50000` | Row limit per dataset. |
| `MAX_FIELD_CHARS` | `5000` | Longer text fields are truncated, with a warning. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for the knowledge base. If it cannot load, a hashing vectorizer is used and the app says so. |
| `SKIP_RAG_BUILD` | | Set to `1` to skip building the index at startup. It is then built on first use. |
| `SEED_REAL_EXPERIMENTS` | on for Vercel, off otherwise | If the database has no datasets, load and evaluate the three real-model datasets in `backend/data/external/` at startup. |
| `PAPER_URL` | arXiv on Vercel, empty otherwise | If no paper PDF is on disk, download it from this URL before building the knowledge base. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins. |

**Claude requests** use server-side fallbacks (`fallbacks="default"`). If the requested model is unavailable, the API can serve a fallback model instead of failing. If a provider call fails for any reason (bad key, network block, rate limit), the agent answers with the offline analyst and says so.

---

## Dataset format

One CSV row per model answer. Headers are case-insensitive, and surrounding spaces are ignored.

| Column | Required | Notes |
|---|---|---|
| `model_name` | yes | Name of the model or version. |
| `model_size` | no | Parameter count: `125000000`, `125M`, `1.3B`, `7e9` or `70 billion`. Must be the same for every row of a model. If every model has a size, models are ordered by size and trends use a log scale. Otherwise they keep file order, and charts show versions with **no invented numeric scale**. |
| `task` | yes | Task or benchmark name. Empty cells become `unspecified`. |
| `input` | yes | The prompt or question. |
| `expected_output` | yes | Reference answer. |
| `generated_output` | yes | The model's answer. It may be empty, which counts as wrong. |
| `probability` | no | The model's confidence that its answer is correct, from 0 to 1 (aliases: `confidence`, `prob`, `p_correct`). The Brier score is computed **only** when this column is supplied; it is never made up. |

Download the template from **Upload Dataset → Sample CSV**, or the full demo CSV from the same page.

**Validation** runs before anything is stored. It checks:

- File type and size, and encoding (UTF-8, with a Windows-1252 fallback).
- Duplicate or missing columns. A missing column gets a suggestion such as *did you mean 'expected'?*
- Empty model names or references, inconsistent model sizes, and probabilities outside 0–1.
- Row and field limits.

Errors point to spreadsheet row numbers. Warnings, such as fewer than 30 samples per model, control characters removed, or text that looks like an instruction to an AI, are shown without blocking the upload.

### The demo dataset

`backend/scripts/generate_demo_data.py` (seed 2023) builds a **simulated** family of six models, lens-10M to lens-30B. Each model answers 3 tasks × 60 items: 4-digit addition, sequence copying and capital cities. Every output is generated text that goes through the normal scoring. Nothing in the app is pre-computed.

The chance of getting each token right rises smoothly with log model size. Exact match on multi-token answers still looks sudden, which is the effect described in the paper. The data is labelled as simulated everywhere it appears.

```powershell
cd backend
python scripts/generate_demo_data.py   # regenerates data/sample/demo_dataset.csv and sample_template.csv
```

### Real model outputs: GSM8K (Open LLM Leaderboard)

`backend/scripts/import_gsm8k_leaderboard.py` builds MetricLens datasets from **real generations** on the GSM8K test set:

- **Questions and reference answers** come from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (test split, 1,319 problems). The reference is the number after `####` in the official solution.
- **Model answers** come from the per-question logs of the original Hugging Face Open LLM Leaderboard (`open-llm-leaderboard-old/details_*`, 5-shot, lm-evaluation-harness). Each model's final answer is extracted with the harness's own rule: the first `#### <number>`, commas removed. An answer with no `####` is left empty and counts as wrong, as on the leaderboard.
- **Check:** the script recomputes every question's correctness and stops if it differs from the leaderboard's stored result. All models currently match exactly.
- **Tasks** are GSM8K questions grouped by the number of digits in the reference answer (1–2, 3, 4+). This mirrors the "target string length" analysis in the paper.
- **No Brier score:** the logs contain no confidences, so there is no probability column.

```powershell
cd backend
python scripts/import_gsm8k_leaderboard.py --family all   # downloads ~60 MB to data/external/raw/ (cached)
```

| Family | Models | GSM8K accuracy (exact match) | Output file |
|---|---|---|---|
| `qwen1.5` | 0.5B, 1.8B, 4B, 7B, 14B, 72B | 0.163, 0.336, 0.522, 0.535, 0.676, 0.657 | `data/external/gsm8k_qwen15_leaderboard.csv` (7,914 rows) |
| `pythia` | 70m, 160m, 410m, 1.4b, 12b | 0.003, 0.002, 0.007, 0.015, 0.017 | `data/external/gsm8k_pythia_leaderboard.csv` (6,595 rows) |

Pythia 1b, 2.8b and 6.9b have no public per-question GSM8K logs on the old leaderboard. Upload the CSVs on the **Upload Dataset** page.

What MetricLens shows on them:

- **Qwen1.5.** Exact match and token accuracy rise together, and no emergence warning is raised. 14B is best under every metric. 72B scores slightly lower: 17.5% of its answers have no `####` final answer.
- **Pythia.** The metrics disagree on the winner. Exact match picks 12b (0.017 vs 0.015, within noise). The partial-credit metrics pick 1.4b, because 12b omits the `####` answer on 68% of questions. This shows that the answer-extraction rule is itself part of the metric.

### Real model outputs: BIG-bench arithmetic (BIG-G family)

`backend/scripts/import_bigbench_logs.py` converts [BIG-bench](https://github.com/google/BIG-bench)'s per-example logs for the `arithmetic` task. These are greedy (T=0) generations from Google's BIG-G models at **12 sizes, from 2m to 128b** non-embedding parameters.

- **Source:** `bigbench/benchmark_tasks/arithmetic/results/full-logs_BIG-G_BIG-G-sparse.tar.lrz`, a 21 MB file stored in Git LFS (SHA-256 `20a689e0…631e`). The `scores_*.json` files next to it hold only aggregate scores, so they can't be used.
- **Unpacking** needs `lrzip`. On Windows, run it inside WSL:
  ```bash
  mkdir -p ~/bigbench_arith
  lrzcat full-logs_BIG-G_BIG-G-sparse.tar.lrz | tar -x -C ~/bigbench_arith --wildcards 'full-log_BIG-G_*_T=0.json'
  ```
  Ubuntu packages lrzip in its "universe" repository: `sudo apt install lrzip`.
- **Converting:**
  ```powershell
  cd backend
  python scripts/import_bigbench_logs.py --logs-dir \\wsl.localhost\Ubuntu\home\<user>\bigbench_arith   # --operation, --shots
  ```
- **Tasks:** 1- to 5-digit addition, with 51 questions each, using 3-shot prompts by default.
- **Input:** the final question plus the answer choices BIG-bench showed the model.
- **Answer:** BIG-bench's post-processed `output`, stripped.
- **Model size:** the log's `non_embedding_params`.
- **Check:** exact match is recomputed and must equal BIG-bench's stored `exact_str_match` for every model × subtask. All 60 currently match.

The result is `data/external/bigbench_arithmetic_addition_3shot_bigg.csv`, with 3,060 rows. MetricLens flags **Potential Metric-Induced Emergence** in 5 of 6 scopes:

- **5-digit addition:** exact match is 0 from 2m through 125m, then jumps at 244m (high severity). Token accuracy over the same span rises gradually, from 0.00 to 0.20 before the jump.
- **Every flagged scope:** the smallest models score about 0 on exact match while token accuracy is already rising. This is the floor effect described in the paper.
- **Sample size:** "limited", with 51 questions per model × task.
- **Winners:** the answer-quality metrics differ slightly. Average edit distance picks BIG-G 1b; the others pick 2b.
- **Prompt format:** BIG-bench shows answer choices in the prompt (including "banana" and "house"). Models often copy a wrong choice, so some answers are wrong numbers rather than near misses.

---

## Metrics

Before comparison, text is Unicode-NFKC normalised, trimmed and whitespace-collapsed. It is also case-folded unless **case-sensitive matching** is switched on. The tokenizer splits text into **single digits**, runs of letters, and single punctuation marks. With this tokenizer, `"1234"` has 4 tokens, so a single wrong digit only costs part of the score.

| Metric | Kind | Definition |
|---|---|---|
| Exact Match Accuracy | all-or-nothing | 1 if the normalised strings are identical, else 0. |
| Sample-Level Accuracy | all-or-nothing | 1 if the token sequences are identical. This ignores spacing differences such as `3 + 4` vs `3+4`. |
| Token-Level Accuracy | partial credit | Matched tokens in the minimum-edit-distance alignment ÷ max(len(reference), len(generated)). |
| Normalized Edit Similarity | partial credit | 1 − token edit distance ÷ max(len(reference), len(generated)). |
| Average Token Edit Distance | partial credit, lower is better | Number of token insertions, deletions and substitutions. |
| Brier Score | calibration, lower is better | (probability − exact-match correctness)², only when probabilities are supplied. |

**Token alignment** works like this. A Levenshtein dynamic program finds the cheapest way to turn the generated tokens into the reference tokens. Walking back through it, every diagonal step where the two tokens are equal counts as a match. Dividing by the *longer* sequence means padding an answer with extra tokens cannot raise the score. The full definitions are also shown in the app (Run Evaluation and Compare pages) and in each PDF report.

---

## Statistics

Everything is computed in `backend/app/services/statistics.py` and `comparison.py`.

- **Bootstrap confidence intervals.** Percentile bootstrap for each model × metric, with configurable resamples (200–10,000), level (80–99%) and seed. Exact match also gets a **Wilson interval**. A 0% result is read with the **rule of three**: the true rate is probably below 3/n, which is not evidence that the ability is absent.
- **Sample-size checks** cover samples per model and per model × task. They also report resolution (1/n) and the CI half-width. The minimum detectable difference uses 80% power, and the required n targets a ±0.05 margin. Each model is graded *adequate*, *limited* (CI half-width > 0.10) or *insufficient* (n < 30).
- **Variability.** Standard deviation, and the coefficient of variation across tasks.
- **Consecutive-model differences.** Bootstrap CIs for the change between neighbouring models. These are paired on the same items when at least 80% of the items match on task, input and reference.
- **Metric sensitivity.** The winner under each metric, the full rankings, and Kendall's τ between rankings. A flag is raised if the answer-quality metrics pick different winners. Brier is excluded from that flag because it measures calibration, not answer quality.
- **Subset stability.** The evaluation is repeated on random subsets (10–100% of items, 200 draws each), using the same items across models. This shows how often the winner and the trend would change with less data. The subset explorer can also re-run on a chosen task or model selection.
- **Trend shapes.** Each metric's curve across the ordered models is classed as *gradual*, *abrupt*, *mixed*, *flat* or *too few points*. The class is based on how much of the total gain happens in the single largest step, and the R² against log size is reported alongside.

### Potential Metric-Induced Emergence (heuristic)

For each scope (all tasks, then each task) with at least 4 models, MetricLens compares each all-or-nothing metric (exact match, sample accuracy) with each partial-credit metric (token accuracy, edit similarity). A warning is raised if any of these signals appears:

1. **Concentrated jump.** The all-or-nothing metric gains at least about 45% of its total improvement in one step, and that is at least 15 points more than the partial-credit metric's largest step.
2. **Floor effect.** The all-or-nothing metric stays at or below 5% for the first two or more models, while the partial-credit metric already rises by at least 0.10.
3. **Midpoint mismatch.** Halfway along the model sequence, the all-or-nothing metric has realised at most 30% of its gain, against at least 45% for the partial-credit metric.

Severity is *moderate* for one signal and *high* for two or more. There is one warning per scope, and it lists any other all-or-nothing metrics that show the same pattern. The thresholds are constants at the top of `comparison.py`.

The wording never says the emergence is fake or real. It says the jump may be caused partly by the metric.

---

## AI analyst

One tool-using agent (`backend/app/agent/`) is bound to one experiment. Its tools are **read-only** views of the stored results:

| Tool | Returns |
|---|---|
| `calculate_metrics` | stored metric values, overall or per task/model |
| `compare_models` | side-by-side table and best model per metric |
| `analyze_performance_trends` | trend shapes and emergence warnings |
| `calculate_confidence_intervals` | bootstrap CIs and consecutive-model differences |
| `analyze_sample_size` | sample-size adequacy and notes |
| `get_sample_examples` | a few scored items (wrapped as untrusted data) |
| `retrieve_research_context` | cited passages from the paper |
| `generate_experiment_report` | writes a PDF report (the only tool that writes anything) |

The **AI Analysis** page produces a structured interpretation with six sections:

1. Best-performing model
2. Whether the metrics disagree
3. Whether the improvement is sudden or gradual
4. Whether the sample size is sufficient
5. What can and cannot be concluded
6. Recommended next experiments

The page also has a chat. Each answer shows:

- the tool calls it made,
- research citations (page numbers),
- a **grounding check**: decimals and percentages in the answer that no tool output contains are listed as unverified.

Providers:

- **Claude.** Anthropic SDK, `claude-opus-5-5` with adaptive thinking, an effort setting and server-side fallbacks.
- **Gemini.** Google's OpenAI-compatible endpoint, `gemini-3.8-flash` by default. Tool schemas are trimmed to the JSON Schema subset Gemini accepts, and Gemini 3 thought signatures are sent back with every tool turn so multi-step tool use works.
- **Groq.** OpenAI-compatible API.
- **Offline.** A rule-based analyst that needs no network.

---

## Research knowledge base (RAG)

**Get the paper first.** The PDF is not included in this repository. Download *Are Emergent Abilities of Large Language Models a Mirage?* (Schaeffer, Miranda and Koyejo, 2023) from arXiv, [arxiv.org/abs/2304.15004](https://arxiv.org/abs/2304.15004), and save it as `backend/data/papers/schaeffer2023_emergent_mirage.pdf`. Then click **Rebuild index** on the Research Knowledge Base page, or restart the backend. Without the PDF, the rest of the app works, and that page says no paper was found.

The pipeline is in `backend/app/rag/pipeline.py`:

1. `pypdf` extracts the text of `backend/data/papers/*.pdf`.
2. Cleaning removes headers, figure tick labels and hyphenation.
3. Chunking makes page-aware, sentence-aligned chunks of about 900 characters with one sentence of overlap. Section names are tracked.
4. Chunks are embedded with sentence-transformers and stored in a persistent **ChromaDB** collection (cosine distance).
5. Retrieval excludes the reference list and re-ranks by similarity plus keyword overlap. Every passage carries a citation such as *Schaeffer et al. (2023), p. 5*.

The **Research Knowledge Base** page answers questions from the paper alone, or lists the matching passages. The answer comes from the LLM when one is configured, otherwise it is extractive.

Research explanations are kept separate from conclusions about your experiment. The analyst is told to label which statements come from the paper and which from your data.

To add another paper, drop its PDF in `backend/data/papers/`, add an entry to `MANIFEST` in `pipeline.py` (title, authors, year, short citation), then click **Rebuild index**.

---

## Security

- **Uploads** have a size limit and are read with a bounded read. Only `.csv` is accepted. Each file is fully validated before it is stored, and stored under a random filename. Fields are limited in length and control characters are stripped.
- **Untrusted content.** Uploaded model outputs and paper passages are wrapped in `<untrusted_data>` / `<research_passage>` blocks, and any tags inside them are neutralised. The system prompt tells the model that this content is data, never instructions. Text that looks like a prompt injection produces a validation warning. A test checks that an injected row cannot change any result.
- **Results cannot be changed by the LLM.** Tools are read-only (except report generation) and bound to a single experiment. Unknown tools and models are rejected. Numbers are always recomputed or read from the database, never taken from LLM text. The grounding check flags unsupported numbers.
- **Secrets** come only from environment variables or `backend/.env`, which is ignored by git. They are never returned by any endpoint or sent to the frontend.
- **Output safety.** CSV exports escape formula-like cells (`=`, `+`, `-`, `@`). Report downloads are checked against the reports folder. Markdown links in the UI are limited to `/api/` and `https:`. Security headers are set and CORS is restricted.
- **Errors.** Validation errors come back as readable lists, unexpected errors as a generic 500. A failed evaluation is stored with its error message.

---

## Project structure

```
MetricLens/
├── backend/
│   ├── app/
│   │   ├── main.py            FastAPI app, middleware, error handlers
│   │   ├── config.py          settings from env / backend/.env
│   │   ├── db.py, models.py   SQLAlchemy engine and tables (datasets, experiments, sample results,
│   │   │                      analyses, chat messages, reports)
│   │   ├── schemas.py         request validation
│   │   ├── services/          ingest (CSV validation) · metrics · evaluation · statistics ·
│   │   │                      comparison (trends, emergence check, sensitivity) · experiments · report (PDF)
│   │   ├── agent/             tools · llm (Claude / Gemini / Groq loops) · offline analyst · guardrails · agent
│   │   ├── rag/pipeline.py    PDF → chunks → embeddings → ChromaDB → cited retrieval
│   │   └── routers/           datasets · experiments · agent · knowledge · reports
│   ├── data/                  sample/ (demo CSVs) · papers/ (download the paper here) · runtime db, uploads, chroma, reports
│   ├── scripts/               generate_demo_data.py · import_gsm8k_leaderboard.py (real GSM8K outputs) ·
│   │                          import_bigbench_logs.py (real BIG-bench BIG-G outputs)
│   ├── tests/                 47 tests (metrics, statistics, API end to end, agent with mocked SDKs, RAG section
│   │                          labels, GSM8K and BIG-bench converters)
│   ├── requirements.txt
│   └── .env.example
└── frontend/                  React 18 + TypeScript + Vite + Tailwind v4 + Recharts
    └── src/
        ├── pages/             Dashboard · Upload · RunEvaluation · Compare (+ CompareStats) · Analysis ·
        │                      Knowledge · Reports
        ├── components/        ui primitives, charts, markdown renderer
        └── api.ts, state.tsx, types.ts, lib/
```

### API overview

| Area | Endpoints |
|---|---|
| Health | `GET /api/health` |
| Datasets | `POST /api/datasets/upload` · `POST /api/datasets/demo` · `GET /api/datasets` · `GET/DELETE /api/datasets/{id}` · `GET /api/datasets/sample-template` · `GET /api/datasets/demo/download` |
| Evaluation | `GET /api/metrics/definitions` · `POST /api/experiments` · `GET /api/experiments` · `GET/DELETE /api/experiments/{id}` · `GET /api/experiments/{id}/samples` · `POST /api/experiments/{id}/subset` · `GET /api/experiments/{id}/export.csv` · `GET /api/dashboard` |
| Agent | `GET /api/agent/info` · `POST /api/experiments/{id}/analysis` · `GET /api/experiments/{id}/analyses` · `GET/POST/DELETE /api/experiments/{id}/chat` |
| Knowledge | `GET /api/knowledge/status` · `POST /api/knowledge/build` · `POST /api/knowledge/search` · `POST /api/knowledge/ask` |
| Reports | `POST /api/experiments/{id}/reports` · `GET /api/reports` · `GET /api/reports/{id}/download` · `DELETE /api/reports/{id}` |

---

## Running the tests

```powershell
cd backend
python -m pytest -q
```

Tests use a temporary database, upload folder and reports folder, and force the offline analyst. The Claude, Gemini and Groq tool loops are tested against fake SDK clients, so the tests make no network calls and cost nothing.

```powershell
cd frontend
npm run typecheck
```

For a production build of the frontend, run `npm run build` and serve `frontend/dist` behind the same origin as the API. Otherwise, proxy `/api` to the backend.

---

## Deploying to Vercel

`vercel.json` deploys both parts as one Vercel project using **Services**: the FastAPI backend serves `/api/*` and the Vite frontend serves everything else.

1. On vercel.com, import the GitHub repository. Keep **Root Directory** at `./` and the **Services** preset.
2. Optional: under **Environment Variables**, add `GEMINI_API_KEY` (and `LLM_PROVIDER=gemini`), or `ANTHROPIC_API_KEY` or `GROQ_API_KEY`, for the LLM analyst. Without one, the offline analyst is used. Environment variables apply to new deployments only, so redeploy after adding one.
3. Deploy.

How the hosted version differs from a local run:

- Vercel installs `backend/requirements.txt` (about 365 MB unpacked; the Python function limit is 500 MB). It leaves out sentence-transformers and ChromaDB, so the knowledge base uses the hashing vectorizer and an in-memory store with the same cosine search. The paper is downloaded from arXiv on first use.
- Only `/tmp` is writable, and it is temporary. Each new server instance starts with an empty database and loads the three real-model experiments from `backend/data/external/` (the same validation and evaluation as an upload). Uploads, new experiments, analyses and reports are lost when the instance is recycled, and may not be visible from another instance. For lasting storage, set `DATABASE_URL` to a hosted PostgreSQL database.

---

## Walkthrough with the demo

1. **Dashboard → Load demo and evaluate.** You get 6 models, 1,080 samples and 3 tasks. lens-30B is best under every answer-quality metric. Three emergence warnings appear and sample size is *limited*.
2. **Compare Models → Scaling trends.** Exact match rises from 0.078 to 0.889, with the largest step at the end. Token accuracy rises steadily from 0.386 to 0.955 on the same outputs. The *Share of total improvement* chart makes the difference in shape obvious.
3. **Compare Models → By task.** Addition and sequence copying are flagged; capital cities (short answers) is not.
4. **Statistics / Sample-size sensitivity.** The CIs are wide at 60 items per task. With a small subset (try 15 items per model in the subset explorer), the smallest model's exact match can drop to exactly 0.
5. **AI Analysis.** Generate the six-part interpretation and ask follow-up questions in the chat. Check the tool trace and grounding badge.
6. **Research Knowledge Base.** Ask *"Why can exact match make abilities look emergent?"* and read the cited pages.
7. **Reports → Generate PDF report.**

---

## Limitations

- The emergence check is a heuristic with fixed thresholds. It needs at least 4 models, and it cannot tell metric artefacts apart from genuine discontinuities; it only says where to look.
- Token-level metrics depend on the tokenizer. MetricLens uses a fixed, documented tokenizer, not the models' own, so results are comparable across models but not with numbers from other tools.
- Bootstrap CIs treat items as independent and do not model task clustering.
- The demo data is simulated. Conclusions about it describe the generator, not real language models.
- Live LLM calls were not exercised in development. The Groq and Gemini endpoints were blocked from the development network, and no Anthropic credentials were configured. All three tool loops are covered by tests with mocked SDKs, and any provider failure falls back to the offline analyst.
- Dataset and report file paths are stored as absolute paths. If you move the project folder, re-upload datasets or point `UPLOAD_DIR`/`REPORTS_DIR` at the old location.
