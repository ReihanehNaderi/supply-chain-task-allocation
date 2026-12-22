# Reproduction package: When is task-by-task design enough? Allocating interdependent supply chain tasks among workflows, AI agents and human approval

Reihaneh Naderi and Janne Huiskonen, LUT University, Lappeenranta, Finland.

This repository holds the code, data and results behind the article of the same title (manuscript under review). The
article prescribes, for a portfolio of interdependent supply chain tasks, one of five execution modes per task:
manual work (M0), a deterministic workflow (M1), an AI step inside a workflow (M2), AI with human approval (M3) or an
autonomous agent (M4). The tasks share a pool of human reviewers, their AI errors are correlated, errors propagate
downstream, and the objective includes the conditional value-at-risk of the error loss. The model is a mixed-integer
programme. It is calibrated with three large language models measured on tasks with known answers and with values
from the literature, and it is evaluated in a four-echelon supply chain simulation whose design and analysis were
fixed before any calibrated run.

Everything needed to check, re-run or extend the results is here. The raw simulation output (about 1.7 GB) is too
large for this repository: the corresponding author provides it on request, and the code regenerates it
deterministically from the seeds (level 3 below).

## Contents

| Folder | What it holds |
|---|---|
| `src/allocation/` | the model: execution modes, the allocation programme (P8), the policies P1–P8, the trade-rule regime change |
| `src/simulation/` | the four-echelon simulator: demand, inventories, the case layer and the review pool, errors becoming events, common random numbers |
| `src/experiments/` | the experimental design, the runner, the store, and the statistics and analysis fixed before the runs |
| `src/instances/`, `src/llm/` | the task instances with known answers (eight archetypes) and the measurement of the language models and the agent |
| `scripts/` | the pipeline, one script per step (see *Reproduction*) |
| `tests/` | the tests of the code, including independently written reference formulations (`tests/reference/`) |
| `prompts/` | the prompts given to the language models, versioned and hashed at load |
| `data/instances/` | the task instances with their known answers |
| `data/raw/` | the task catalogue, the propagation links, the sources of every literature value with its page, the assumptions, the extract of the EU nomenclature change, the exchange rates |
| `data/calibrated_params/` | the measured error rates and every calibrated parameter with its range |
| `data/experiments/` | the Layer C design and the record of the frozen analysis code |
| `results/stage9/` | the result tables of the main experiments, the cell records, the seed rule, the run logs |
| `results/stage11-posthoc/`, `results/stage11-sensitivity/` | the two post hoc runs and the two sensitivity runs, with their code hashes and audits |
| `results/stage11-review/` | the descriptive robustness checks |
| `results/experiment_logs/` | every call and agent episode of the main measurement run (answers, served model, tokens, cost) |
| `results/article-numbers.*` | every number of the article and its online supplement, with its source cell |
| `results/ebti-archive-profile.*` | counts by year of issue from the complete EBTI archive: the source of the customs classification error rates and the rule-change rates |

Comments in the code cite the authors' internal design records ("ADR nnnn") and the stages of the study. The records
are not part of this package; the article and its online supplement give their content. The stages are: 4, the task
catalogue; 5, the measurement of the language models; 6, the parameters; 7, the allocation model; 8, the simulator and
its validation; 9, the experiments; 10, the analysis; 11, the post hoc and sensitivity runs and the figures.

A few notes in the data tables and in the hashed code files cite the same records (`docs/...`); these files are kept
as they were, because the run records or the article's supplement hold their hashes. The path `internal/ebti-full/` in
`data/raw/ebti/manifest.csv` is the complete EBTI archive described under *Data sources and licences*.

## Installation

Python 3.12 (the results were produced with Python 3.12.10 on Windows 11; other systems were not tested).

```
git clone https://github.com/ReihanehNaderi/supply-chain-task-allocation.git
cd supply-chain-task-allocation
python -m venv .venv
.venv\Scripts\activate            # on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q               # the tests of the code
```

The versions in `requirements.txt` are pinned: the simulations reproduce bit for bit only with the same versions. The
MILP is solved by the HiGHS solver bundled with SciPy.

## Reproduction

There are four levels. Level 1 needs only this package, level 2 also the raw simulation output, level 3 computing time
and level 4 API keys. Each can be done without the others.

**1. Check the reported results (minutes).**

```
python scripts/verify_package.py       # every recorded hash: the frozen code, every result table, the run code
python scripts/article_numbers.py check   # recompute every number of the article from the tables
python scripts/make_figures.py         # redraw Figures 1-8 and S1 into article-figures/
```

**2. Re-run the analysis from the raw output (hours).** Obtain the raw output from the corresponding author (three
ZIP files, unpacked at the root of this package) or regenerate it (level 3); it fills `results/stage9/raw/`,
`results/stage11-posthoc/raw/` and `results/stage11-sensitivity/raw/`. Then:

```
python scripts/verify_package.py --raw                       # every raw file against its manifest
python scripts/analyze.py tables results/stage9 --out <dir>  # the 19 pre-specified tables (about 6.5 hours)
python scripts/supplementary.py results/stage9 --unblind --out <dir>   # the further pre-specified quantities
python scripts/exploratory.py results/stage9 --out <dir>     # the post hoc, exploratory analyses
python scripts/posthoc_analysis.py results/stage11-posthoc --out <dir>
python scripts/posthoc_analysis.py results/stage11-sensitivity --out <dir> --layers posthoc-C-reviewer,posthoc-D-tail
python scripts/review_checks.py                              # the descriptive robustness checks
```

Compare each table with the shipped one by its SHA-256 (the folder's `manifest.csv`).

**3. Re-run the simulations (days).** Every replication is seeded (replication r uses seed 100001 + r), and the number
of replications follows the rule fixed before the pilot (`results/stage9/seed-rule.json`: R = 300 in Layers A and B,
20 in Layer C).

```
python scripts/stage9_run.py A --R auto --workers 6   # likewise B, C, grids, robustness, sensitivity, oat,
                                                      # added, stability, modemap, pvmap; R from the seed rule
python scripts/stage9_run.py posthoc-A-lifted --R 300 --workers 6 --out results/stage11-posthoc   # and posthoc-B-holdeA
python scripts/stage9_run.py posthoc-C-reviewer --R 300 --workers 6 --out results/stage11-sensitivity   # and posthoc-D-tail
```

On the authors' laptop the main runs took about 4.8 days, the post hoc runs about 19 hours and the sensitivity runs
about 2.3 hours. The code is deterministic given the seeds (a test runs the same seed twice and compares the
results bit for bit), so the pinned versions should reproduce the output exactly; another operating system or
processor may differ in the last digits.

**4. Re-run the measurement of the language models (a day; costs money).** Copy `.env.example` to `.env`, add the API
keys, and run `python scripts/run_stage5.py --mode main --workers 4`. The main run made 27,229 calls and 1,200 agent
episodes at a cost of about USD 134. The served models change over time, so a new run will not reproduce the logged
answers exactly; the logged answers are in `results/experiment_logs/`, and
`python scripts/stage5_analysis.py results/experiment_logs/20261114T102748-main-scored.jsonl --agents
results/experiment_logs/20261114T102748-main-agents.jsonl` recomputes the measured error rates from them.

The further steps of the pipeline: `scripts/fetch_ebti.py`, `profile_ebti.py`, `find_cn_measures.py` and
`fetch_cn_regulations.py` download and profile the public customs and EU-law data; `build_stage5_instances.py`
builds the task instances; `build_stage6_params.py` builds the parameter tables (`--check` compares them with the
shipped ones); `stage7_tractability.py` and `stage8_validation.py` run the checks of the model and the simulator.
Four helpers check single steps: `stage5_defect_review.py` lists the instances on which all three models give the same
answer and it differs from the known one, `reviewer_evidence.py` compares the reviewer model with the published rates, and `stage9_status.py` and
`posthoc_audit.py` check a finished run against its design.

## From the article to the files

| Exhibit | Source in this package |
|---|---|
| Figure 1 (the model), Figure 2 (the study design) | drawn by `scripts/manuscript/fig_model.py` and `fig_design.py` (counts from `results/article-numbers.yml`) |
| Figure 3 (H3) | `results/stage9/analysis/points.csv` |
| Figure 4 (the mode map) | `results/stage9/analysis/modemap.csv` |
| Figure 5 (when joint design gains more) | `results/stage9/analysis/tornado.csv` |
| Figures 6 and 7 (benchmarks; misspecified parameters) | `results/stage9/analysis/paired.csv` |
| Figure 8 (the post hoc runs) | `results/stage9/analysis/paired.csv`, `results/stage11-posthoc/analysis/paired.csv` |
| Figure S1 (where P8 does not win) | `results/stage9/analysis/notwin.csv` |
| Table 1 (the closest works) | the authors' coding of the literature (online supplement S7) |
| Table 2 (modes and policies) | the model (`src/allocation/`) |
| Table 3 (the hypotheses) | `results/stage9/analysis/hypotheses.csv`, `verdicts.csv` |
| Table 4 (robustness) | `results/stage9/analysis/paired.csv`, `layer_b.csv` |
| Tables S1–S2 (tasks and parameters) | `data/raw/task-catalogue.csv`, `data/calibrated_params/stage6-*.csv`, `data/raw/stage6-sources.csv` |
| Tables S3–S6 (further results) | `results/stage9/analysis/hypotheses.csv`, `paired.csv`, `layer_b.csv`, `results/stage9/analysis-extra-oat/extra_oat_paired.csv` |
| Table S7 (hashes) | `data/experiments/analysis-freeze.json` and the result folders' manifests |
| Tables S8–S9 (the literature map) | the authors' coding of the literature (online supplement S7) |
| every number in the text | `results/article-numbers.csv` (value and source cell) |

## Integrity

- The analysis code (`src/experiments/analysis.py`, `stats.py`, `pilot.py`, `scripts/analyze.py`) was frozen before
  any calibrated run; its SHA-256 is recorded in `data/experiments/analysis-freeze.json` (files hashed with LF line
  endings). One later change, made before any corrected table was read, fixed the row order of two tables; the
  original tables are kept in `results/stage9/analysis-original/`.
- Every result table was written with its SHA-256 into its folder's `manifest.csv` before it was read.
- The code of the post hoc and sensitivity runs is recorded by its SHA-256 in each run folder (`code-hashes.csv`).
  `src/experiments/design.py` and `scripts/posthoc_analysis.py` were extended after the post hoc runs, for the
  sensitivity runs, so their post hoc hashes differ. The extended code regenerates every recorded post hoc cell
  (cell key, policy, scenario and seeds) and reproduces the six post hoc tables bit for bit from the raw output of
  the runs.
- Commit identifiers in the cell records refer to the authors' version control.

## Data sources and licences

- The binding tariff information decisions in the customs instances (`data/instances/A1.jsonl`, `A2-cn.jsonl`) are from
  the European Commission's EBTI database (https://ec.europa.eu/taxation_customs/dds2/ebti/), and the codes that the
  Combined Nomenclature 2027 splits (`data/raw/eurlex/cn-2027-splits.jsonl`) from EUR-Lex. They
  are reused under the European Commission's reuse notice (Commission Decision 2011/833/EU; the licence the EU open
  data portal gives the EBTI dataset), under which the Commission's content is licensed CC BY 4.0. They are
  verbatim extracts arranged with the authors' fields. Source: European Commission, (c) European Union.
- The complete EBTI archive of 22 October 2026 (1,053,519 decisions, 397 MB; listed with its SHA-256 in
  `data/raw/ebti/manifest.csv`) is not part of this package; the authors provide it on request. It is the source of
  two things: the counts in `results/ebti-archive-profile.md`, from which the classification error rates and the
  rule-change rates are taken (rows V042, V043, V077 and V079–V083 of `data/raw/stage6-sources.csv`), and the
  samples of customs instances in `data/instances/A1.jsonl` and `A2-cn.jsonl`, which are shipped. The scripts that read
  it (`scripts/profile_ebti.py --archive`, `src/instances/a1_ebti.py`, `src/instances/a2_cn.py`) expect it at
  `data/raw/ebti-full/`. The manifest also lists the database's daily files of 19 September to 22 October 2026, which
  no result uses; `scripts/fetch_ebti.py` downloads the current ones.
- The exchange rates (`data/raw/ecb-usd-eur-2026.csv`) are statistics of the European Central Bank. Source: ECB.
- Every value taken from the literature is listed in `data/raw/stage6-sources.csv` with its source and page.
- The code is under the MIT licence, and the authors' data and results under CC BY 4.0 (`LICENSE`). Please cite the
  article and this package (`CITATION.cff`).

## Contact

Reihaneh Naderi (corresponding author), LUT University: Reihaneh.Naderi@lut.fi
