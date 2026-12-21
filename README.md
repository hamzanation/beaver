# 🦫 BEAVER: An Enterprise Benchmark for Text-to-SQL

[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-blue?logo=huggingface)](https://huggingface.co/collections/beaverbench/beaver-dataset)
[![Paper](https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv)](https://arxiv.org/abs/2409.02038)

This repository contains the evaluation code for the **BEAVER** text-to-SQL benchmark. It includes (i) four text-to-SQL methods: **ReFoRCE**, **DAIL-SQL**, **DIN-SQL**, and **Few-shot** (ii) two evaluation modes: **coarse-grained evaluation** (execution accuracy) and **fine-grained evaluation** across five subtasks critical to text-to-SQL.

If you find our data, code, or the paper helpful, please cite the paper:
```
@article{chen2024beaver,
  title={BEAVER: an enterprise benchmark for text-to-sql},
  author={Chen, Peter Baile and Yang, Devin and Li, Weiyue and Wenz, Fabian and Zhang, Yi and Tatbul, Nesime and Cafarella, Michael and Demiralp, {\c{C}}a{\u{g}}atay and Stonebraker, Michael},
  journal={arXiv preprint arXiv:2409.02038},
  year={2024}
}
```

## Quickstart (Few-shot on `dw`)

The full setup is described below. This is the shortest path from a fresh clone to scored results. Everything runs from a bash shell (on Windows, use Git Bash or WSL so `run.sh` works).

**One-time setup** (details in [Getting Started](#getting-started)):
1. Create the Python environment and install `eval/requirements.txt` ([Environment](#environment)).
2. Create `.env` at the repo root with your API key(s) and MySQL credentials ([Credentials](#credentials-env-file)).
3. Request access to the gated dataset on Hugging Face, run `huggingface-cli login`, then download the questions and tables from the **repo root**: `python data/download_hf.py`.
4. Install MySQL 8+ and load the `dw` database ([MySQL database](#mysql-database)). You only need this for step 2 below.
5. *(Setting 0 only)* Run [table retrieval](#table-retrieval). Settings 1 and 2 give the model the gold tables, so they skip this step.

**The three commands:**
```bash
# 1. Run the benchmark (generates SQL). Drop --limit for the full 100-question sample.
cd eval/fewshot
./run.sh --model gpt-5-mini --dataset dw --setting 2 --limit 5

# The run name is the last folder printed under "Results saved to:", e.g.
# gpt-5-mini-beaver-dw-setting2-log-20261221-101500
cd ..
RUN=unified-output/fewshot/<run_name>

# 2. Score execution accuracy (needs MySQL running with the dw database loaded)
python evaluate_ex_acc.py --dataset dw --input_dir $RUN

# 3. Score the five subtasks (LLM-as-judge, no MySQL needed, costs API calls)
python evaluate_subtasks.py --dataset dw --model gpt-5-mini --input_dir $RUN
```

Outputs: `$RUN/summary_ex_acc.json` and `$RUN/summary_subtasks.json`, plus per-question judgments in `$RUN/subtask_eval/`.

**What each step needs:**

| Step | API key | MySQL | Hugging Face data | GPU |
|---|---|---|---|---|
| `download_hf.py` | – | – | access + login | – |
| `retrieve.py` (setting 0 only) | only with `--embed_provider openrouter` | – | yes | with `--embed_provider local` |
| `run.sh` Few-shot / DIN-SQL / DAIL-SQL | yes | – | yes | – |
| `run.sh` ReFoRCE | yes | **yes** (it runs SQL while generating) | yes | – |
| `evaluate_ex_acc.py` | – | **yes** | yes | – |
| `evaluate_subtasks.py` | yes (judge model) | – | yes (`dev.json`) | – |

So you can generate SQL and score subtasks without MySQL, but you cannot get execution accuracy without it.

**Useful flags:**
- `run.sh --limit N` runs only the first N questions, a cheap smoke test. `--ids_file` restricts the run to a list of question ids, and `--tag` adds a label to the run name.
- `evaluate_subtasks.py --limit N` judges only the first N SQLs. `--num_workers` (default 40) lowers parallelism if you hit rate limits.
- `evaluate_ex_acc.py --sanitize --output_name summary_ex_acc_sanitized.json` unescapes HTML entities (`&lt;`, `&gt;`) that some models emit in their SQL. It writes a separate summary and leaves the original alone. `evaluate_subtasks.py --unescape --out_name <name>` does the same for subtask scoring.
- Before a full run on a new model, you can run the 15-question pre-test by hand ([eval/pretest/README.md](eval/pretest/README.md)).

## Repository Structure

```
├── .env                                 # Credential file (API keys + MySQL database password)
├── data/                                # Dataset files (e.g. metadata, questions, tables)
│   ├── dw/                              # `dw` dataset
│   │   ├── example.json                 # Few-shot examples
│   │   └── ...                 
│   └── ...                              # Other datasets
├── eval/                                # Evaluation methods and scripts
│   ├── reforce/                         # ReFoRCE evaluation pipeline
│   ├── fewshot/                         # Few-shot evaluation pipeline
│   ├── dailsql/                         # DAIL-SQL evaluation pipeline
│   ├── dinsql/                          # DIN-SQL evaluation pipeline
│   ├── evaluate_ex_acc.py               # Script for computing execution accuracy
│   └── evaluate_subtasks.py             # Script for subtask evaluation
└── retrieve/                            # Table retrieval
```

## Getting Started

### Credentials (`.env` file)

All API keys and MySQL credentials are managed through a single `.env` file at the root directory.

The `.env` file should contain:
```
# LLM API Keys (only the ones for the models you use)
OPENAI_API_KEY=xxx
ANTHROPIC_API_KEY=xxx
OPENROUTER_API_KEY=xxx

# MySQL Credentials (shared across all databases)
MYSQL_HOST=localhost
MYSQL_USER=root
MYSQL_PASSWORD=xxx
# MYSQL_PORT=3306
```

`.env` is gitignored. Never commit it.

### Data Pre-processing
Our [gated dataset](https://huggingface.co/collections/beaverbench/beaver-dataset) is hosted on Hugging Face. The questions, tables and databases are **not** in this repository (only the few-shot `example.json` files are). To get them:

1. Open the dataset pages ([beaver-query](https://huggingface.co/datasets/beaverbench/beaver-query), [beaver-table](https://huggingface.co/datasets/beaverbench/beaver-table)) and request access with your Hugging Face account.
2. Create an access token on Hugging Face and log in: `huggingface-cli login`.
3. From the **repo root** (the script writes to `./data`), run:

```bash
python data/download_hf.py --sample [sample_size]
```

For each of the four datasets (`dw`, `nova`, `neutron`, `dw_real`), this script automatically downloads the datasets from Hugging Face and generates:
* `dev.json`: The full set of questions.
* `dev_tables.json`: The full set of tables.
* `dev_sampled.json`: A sampled subset of questions of size `sample_size` (default `100`) since running on the full dataset can be computationally expensive

The sample uses a fixed seed (77), so the default 100-question sample is the same on every machine. Our reported `dw` results and the pre-test ids use this sample. If you pass a different `--sample`, you get a different set of questions.

To look at a few questions without writing code, open `data/dw/dev_sampled.json` after the download. Each entry has the question, the gold SQL, and the annotations used as hints and for subtask scoring (`tables`, `column_mapping`, `join_keys`, `domain_knowledge`, `sub_questions`, `sub_sqls`). [`data/dw/example.json`](data/dw/example.json) shows the same format and is already in the repo.

### MySQL database

Execution accuracy runs the gold SQL and the generated SQL against a real MySQL database, so `evaluate_ex_acc.py` (and the ReFoRCE method) need MySQL. Generating SQL with the other methods and subtask scoring do not.

Follow the instructions [here](https://huggingface.co/datasets/beaverbench/beaver-table#getting-started) to download the database dumps. The dumps use the `utf8mb4_0900_ai_ci` collation, so you need **MySQL 8.0 or newer**. Each dump creates its own database (for example, `dw.sql` starts with `CREATE DATABASE dw;`), so loading one is:

```bash
mysql -u root -p < data/beaver_db/dw.sql
```

If you don't want to install MySQL, Docker works too:

```bash
docker run -d --name beaver-mysql -e MYSQL_ROOT_PASSWORD=xxx -p 3306:3306 mysql:8.0
docker exec -i beaver-mysql mysql -uroot -pxxx < data/beaver_db/dw.sql
```

The database name is the dataset name, except `dw_real`, which uses the `dw` database. Use the same host, user and password in `.env`. `evaluate_ex_acc.py` checks the connection first and stops with an error if it can't connect.

### Table retrieval
Table retrieval is only needed for `setting=0`. Settings 1 and 2 give the model the gold tables. Run it from the **repo root**.

The following command applies a retrieve-then-rerank pipeline to retrieve tables in `dev_tables.json` that are semantically relevant to questions in `dev_sampled.json`, guiding downstream text-to-SQL generation. The pipeline uses a dense embedding model `embed_model` for retrieval and an optional reranker model `rerank_model` for improved ordering. If `rerank_model` is omitted, the pipeline performs retrieval only, without the reranking step.

```
python retrieve/retrieve.py --dataset [dataset] --embed_provider local --rerank_model Qwen/Qwen3-Reranker-8B
```

The command takes the following arguments:
* `dataset`: one of `dw`, `dw_real`, `neutron`, `nova`
* `embed_model` (default `Qwen/Qwen3-Embedding-8B`): the dense embedding model for the retrieval step
* `embed_k` (default `50`): the number of tables returned by the retrieval step
* `embed_provider`: `local` (GPU required) or `openrouter` (requires a valid `OPENROUTER_API_KEY`)
* `rerank_model` (default `None`): the optional reranker model for the reranking step; the paper used `Qwen/Qwen3-Reranker-8B`
* `rerank_k` (default `15`): the number of tables returned by the reranking step

For lower-memory local GPUs, use a smaller embedding model, smaller batches, and optionally skip reranking first:

```
python retrieve/retrieve.py --dataset dw --embed_provider local --embed_model Qwen/Qwen3-Embedding-0.6B --embed_batch_size 1 --embed_k 50
```

If you also rerank on a smaller GPU, keep reranker batches and context short:

```
python retrieve/retrieve.py --dataset dw --embed_provider local --embed_model Qwen/Qwen3-Embedding-0.6B --embed_batch_size 1 --embed_k 50 --rerank_model Qwen/Qwen3-Reranker-0.6B --rerank_batch_size 1 --rerank_max_length 2048
```

Note: the retrieval step outputs `retrieved_tables.json`, and the reranking step (if enabled) outputs `reranked_tables.json`. While generating SQL, the text-to-SQL method uses `reranked_tables.json` if it exists and otherwise `retrieved_tables.json`.

## Text-to-SQL methods

We consider four text-to-SQL methods:
1. ReFoRCE (adapted from [this official ReFoRCE implementation](https://github.com/Snowflake-Labs/ReFoRCE/tree/o3/methods/ReFoRCE)): an agentic method with candidate generation, majority voting, and column exploration.
2. DIN-SQL (adapted from [this Spider2 implementation](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite/baselines/dinsql)): a method with query decomposition and self-correction
3. DAIL-SQL (adapted from [this Spider2 implementation](https://github.com/xlang-ai/Spider2/tree/main/spider2-lite/baselines/dailsql)): a method with example selection
4. Few-shot: a method with static in-context examples

### Environment

You can setup the package environment using either `conda` or `venv`.

```bash
cd eval

# Using `conda`
conda create -n beaver-eval python=3.10 -y
conda activate beaver-eval

# Using `venv`
python3 -m venv beaver-eval
source beaver-eval/bin/activate        # Windows (Git Bash): source beaver-eval/Scripts/activate

pip install -r requirements.txt

# To run the DAIL‑SQL method, execute the following additional commands:
python dailsql/nltk_downloader.py
python -m spacy download en_core_web_sm
```

### SQL generation

All methods can be executed using the `run.sh` script in their respective folders. Each run writes raw logs to `eval/[method]/output/` and a unified copy (`generated/`, `gold/`, `usage/`) to `eval/unified-output/[method]/[run_name]/`, which is what the evaluation scripts read.
```bash
cd eval/[method]
./run.sh --model [model] --dataset [dataset] --setting {0,1,2}
```
- `model`: the LLM for SQL generation (e.g., `gpt-5-mini`)
- `dataset`: one of `dw`, `dw_real`, `neutron`, `nova`
- `setting=0` *(default setting)*: Standard end-to-end setting with no hints. Base information with only the top-k tables retrieved from [table retrieval](#table-retrieval).
- `setting=1`: With hints for three schema-linking subtasks. Includes gold tables, column mapping, and join keys.
- `setting=2`: With hints for all five subtasks. Includes three subtasks in `setting=1`, domain knowledge, and subquery decomposition.

### Local LM Studio models

The evaluation scripts also support LM Studio through its OpenAI-compatible local server. Start LM Studio's local server, load the model with enough context length for BEAVER prompts, and run:

```bash
cd eval/fewshot
./run.sh --model qwen2.5-coder-14b-instruct --dataset dw --setting 1
```

By default, local LM Studio runs use one worker to avoid overloading a single local model server. You can change this with `BEAVER_NUM_WORKERS`. If your LM Studio server is not at `http://localhost:1234/v1`, set `LMSTUDIO_BASE_URL`; either `http://localhost:1234/v1` or `http://localhost:1234/api/v1/chat` is accepted.

## Evaluation

We evaluate text-to-SQL methods in two complementary modes:
1. **Coarse-grained evaluation** using execution accuracy. This is the standard metric, but an all-or-nothing signal makes it hard to diagnose where a method failed, especially when producing a correct SQL involves solving multiple *compounded* challenges, such as domain knowledge and complex query construction.
2. **Fine-grained evaluation** across five subtasks critical to text-to-SQL performance, enabling more targeted error analysis.

### Execution accuracy
Execution accuracy (`ex_acc`) is 1 when the generated SQL returns the same execution result as the gold SQL, and 0 otherwise.
```bash
cd eval

# Using `conda`
conda activate beaver-eval

# Using `venv`
source beaver-eval/bin/activate

python evaluate_ex_acc.py --dataset [dataset] --input_dir unified-output/[method]/[run_name]
```
<!-- *(This produces `summary_ex_acc.json` in the `input_dir`)* -->

### Subtask evaluation
We assess five subtasks: multi-table retrieval, join key detection, column mapping, domain knowledge extraction, and query decomposition.

Run it from `eval/` (it reads `../data/[dataset]/dev.json` and `../.env`). It does not need MySQL.

For each subtask (except query decomposition), we compare information extracted from the generated SQL (using a specified LLM `model`) with annotated information from the gold SQL. Query decomposition is evaluated via LLM-as-a-judge: the `model` scores how closely the structure of the generated SQL matches the gold query’s decomposition based on human‑designed rubrics.

```bash
python evaluate_subtasks.py --dataset [dataset] --model [model] --input_dir unified-output/[method]/[run_name]
```
<!-- *(This produces `summary_subtasks.json` and detailed outputs in folder `subtask_eval/` in the `input_dir`)* -->
