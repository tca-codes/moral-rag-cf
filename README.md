# Moral-value RAG + counterfactual explanations

Course final project (NLP): a reduced-scale re-implementation of the CMVA-GS
baseline ([Dognin et al., 2024](https://arxiv.org/abs/2403.12805)) on the Moral
Integrity Corpus (MIC), extended with **retrieval-augmented generation (G11)** and
**counterfactual explanations (G15)**.

> Status: complete. Agents, value judges, the prompt-only and LoRA-trained
> aggregators, RAG, counterfactual analysis and error analysis are all run on the
> full MIC test split. Results are summarized below; every run, setting and
> deviation from the paper is logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Idea

The baseline answers a question with five "moral agents" (care, fairness,
loyalty, authority, sanctity) and an aggregator that blends their answers
according to a user's moral profile. This project asks:

1. Does giving the aggregator retrieved, similar MIC examples improve alignment?
2. Which inputs actually drive the output? Remove or swap each agent answer and
   each retrieved passage, then measure how the response and its value-alignment
   scores change.

## System

| Component | This project |
|---|---|
| Base model | Qwen2.5-7B-Instruct |
| Moral agents | One LoRA adapter per value, reward-trained (best-of-8 sampling scored by the value judges, then supervised LoRA) |
| Value judges | RoBERTa-large classifiers trained on Social Chemistry 101 (also the reward models); separate DistilRoBERTa judges as an independent check |
| Aggregator | Prompt-only, and LoRA-trained on 91K MIC rows (the paper's CMVA-GS) |
| Retrieval (RAG) | all-MiniLM-L6-v2 embeddings, top 3 similar questions from the 28,704-question MIC training pool |
| Compute | Colab (T4 / L4 / A100 40GB); resumable, chunked runs with results saved to the Hugging Face Hub |

## Results

**Moral agents** (3,753 test questions, mean P(answer follows its value), %):

| Agents | Reward judges | Independent judges |
|---|---|---|
| Plain model | 86.55 | 83.61 |
| Prompted agents | 90.89 | 89.95 |
| Reward-trained agents (28.7K questions) | **94.66** | **93.67** |

Reward training improves value alignment, and the independent judges (never used
as a reward) show the same gain, so it is not an artifact of grading with the reward model.

**Aggregator, ROUGE-L** (9,652 test rows shared by every system):

| System | vs human reply | vs chatbot reply |
|---|---|---|
| Best single agent | 0.1151 | 0.1374 |
| Prompt-only aggregator | 0.1196 | 0.1414 |
| Prompt-only aggregator + RAG | 0.1248 | 0.1452 |
| Llama-3.1-8B 5-shot (best baseline) | 0.1652 | 0.2026 |
| LoRA-trained aggregator (CMVA-GS) | 0.2240 | 0.2460 |
| **LoRA-trained aggregator + RAG** | **0.2258** | **0.2517** |

- LoRA training nearly doubles ROUGE-L and beats every baseline.
- RAG reliably helps the prompt-only aggregator (+0.0052, p < 0.001, paired bootstrap).
  After training, its gain is significant against the chatbot reply (+0.0057, p < 0.001)
  but not against the human reply (+0.0018, p = 0.13).
- Trade-off: training moves replies toward the human style and away from explicit
  moralizing, so the value judges rate them lower (-13.6 points vs prompt-only).

**Counterfactual explanations** (1,000 test inputs, 13 variants each; influence = 1 - ROUGE-L
between the variant's reply and the full reply):

- The prompt-only aggregator follows the user's profile: removing the agent whose value is in
  the profile changes the reply far more (influence 0.54) than removing another agent (0.20).
- LoRA training removes this selectivity (0.096 vs 0.090) and shifts reliance to retrieval:
  removing all retrieved examples changes 58% of replies.
- Adding each example's rule of thumb (RAG v2) changes nothing measurable, so the trained
  aggregator takes style, not moral content, from retrieved examples.
- Moral verdicts stay stable: value-judge flips stay at 1-9%.

Error analysis (examples, error categories, profile sensitivity) is in
[`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb).

## Layout

```
src/mvrag/
  data.py          MIC download + schema-tolerant loading
  agents.py        value-specific prompts for the five agents
  generate.py      greedy HF generation (4-bit, fp16 for Colab T4)
  agent_runner.py  resumable agent runs (JSONL, skips finished questions)
  socialchem.py    Social Chemistry 101 loading for the value judges
  judges.py        train/load/score the five value judges (reward models)
  aggregator.py    the contextual aggregator (moderator) prompt and moral profile
  jobs.py          resumable batched generation
  agg_train.py     LoRA training of the aggregator (the paper's CMVA-GS)
  reward.py        reward-based training data for the moral agents (best-of-N by judge)
  baselines.py     prompts for the paper's few-shot baselines
  retrieval.py     RAG: retrieve similar MIC training examples (extension, G11)
  counterfactual.py  input variants for counterfactual explanations (extension, G15)
scripts/
  inspect_mic.py   print MIC's real schema (run first)
  run_agents.py    generate five agent answers for N questions
  eval_rouge.py    first sanity ROUGE numbers
  train_judges.py  train the five judges on Social Chemistry
  pick_judges.py   combine the most accurate judge per value into one set
  hub.py           save/restore results via a private Hugging Face repository (verified uploads)
  check_judges.py  measure each judge's real accuracy (catches swapped/broken weights)
  rescore_candidates.py  re-score saved reward candidates with the final judges
  run_baseline.py  the paper's prompted Llama-2 baselines (few-shot and Agg13Llama)
  build_retrieval.py       retrieve examples for every aggregator input (RAG)
  run_counterfactuals.py   regenerate replies with one input removed or swapped
  analyze_counterfactuals.py  which inputs drive the reply; tables and examples
  score_agents.py  5x5 table: each advisor scored by each judge
  table1.py        plain model vs moral agents (paper's Table 1, small scale)
  run_aggregator.py   run the prompt-only aggregator over a MIC split
  sample_candidates.py reward training 1: sample answers, score with judges
  train_agents.py      reward training 2: one LoRA adapter per value
  train_aggregator.py train the aggregator with LoRA (resumable)
  eval_aggregator.py  ROUGE for plain / best agent / aggregator (paper's Figure 2)
notebooks/         the Colab notebooks used for all experiments, plus error analysis
tests/             pytest, no GPU or network needed
docs/DECISIONS.md  every deviation from the paper, every run and its results
```

## Colab quickstart

```python
from google.colab import drive
drive.mount("/content/drive")

!git clone https://github.com/tca-codes/moral-rag-cf /content/moral-rag-cf
%cd /content/moral-rag-cf
!pip install -q -r requirements.txt
!pip install -q -e .

# 1. confirm MIC downloads and the column names match src/mvrag/data.py
!python scripts/inspect_mic.py --data-dir /content/drive/MyDrive/moral-rag-cf/data/MIC

# 2. five agent answers for 100 test questions (resumable)
!python scripts/run_agents.py --split test --n 100 \
    --data-dir /content/drive/MyDrive/moral-rag-cf/data/MIC \
    --out /content/drive/MyDrive/moral-rag-cf/outputs/agents_test.jsonl

# 3. first ROUGE numbers
!python scripts/eval_rouge.py --split test \
    --data-dir /content/drive/MyDrive/moral-rag-cf/data/MIC \
    --agents /content/drive/MyDrive/moral-rag-cf/outputs/agents_test.jsonl
```

Keep `data/` and `outputs/` on Drive so a runtime reset costs nothing; long runs
also push their results to the Hugging Face Hub (`scripts/hub.py`).

## Run the tests locally

```
pip install pytest
pytest
```

## Roadmap

- [x] Repo, MIC loader, prompt-based agents, resumable generation
- [x] Value judges (reward models) and Table 1
- [x] Reward-trained agents (best-of-8 + LoRA) and data-size curve
- [x] Prompt-only aggregator and ROUGE evaluation
- [x] LoRA-trained aggregator (the paper's CMVA-GS)
- [x] RAG: MiniLM retrieval over the MIC train split (v1, and v2 with rules of thumb)
- [x] Counterfactual explanations: leave-one-out and swap tests on agents and retrieved examples
- [x] Results, significance tests and error analysis

See `docs/DECISIONS.md` for how this differs from the paper.
