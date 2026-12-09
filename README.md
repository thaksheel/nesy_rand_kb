# Neuro-Symbolic LLM Benchmark

This repository evaluates LLMs on neuro-symbolic reasoning datasets. The goal is to build benchmark datasets that are difficult to answer through memorization, and to use model evaluations to measure that difficulty. The pipeline supports OpenAI (GPT-4o, GPT-5, GPT-6), Anthropic (Claude 5.5) and Hugging Face models (Qwen, Llama) through LangChain. Other providers can be added in `src/llm_provider.py`.

## Quick start

1. **Install the dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Add your API tokens** to a local `.env` file. You only need the ones for the providers you use:

   ```
   OPENAI_TOKEN=...
   ANTHROPIC_TOKEN=...
   HF_TOKEN=...
   ```

3. **Put the data in place**

   ```
   data/kb/rand_kb1.txt ... rand_kb10.txt      # knowledge bases
   data/kb/queries1.txt ... queries10.txt      # queries: [atom], YES|NO, depth.
   data/reference.txt                          # optional reasoning example
   data/baselines/ProntoQA/dev.json            # optional baselines (Logic-LM format)
   data/baselines/ProofWriter/dev.json
   data/baselines/LogicNLI/dev.json
   ```

4. **Check the pipeline without API calls.** In `run.py`, set:

   ```python
   models=[MODELS["mock"]]
   evaluation=EvalConfig(n_samples=2, limit_per_kb=5)
   ```

   Then run `python run.py`. It should finish in seconds and write `exports/paper/`.

5. **Run the real evaluation.** Choose the models in `run.py` and run:

   ```bash
   python run.py
   ```

   If the run stops, run the same command again. It continues from the last saved answer.

## What `run.py` does

Everything is controlled by one `Config` object in `run.py`:

```python
cfg = Config(
    models=[MODELS["gpt-4o"], MODELS["gpt-5"], MODELS["gpt-6-luna"], MODELS["qwen3-8b"]],
    prompts=[Prompt(method=m, num_examples=10, answer_format=AnswerFormat.REASONING) for m in Methods],
    nesy=(),                                   # e.g. ("aristotle",) once implemented
    preprocess=PreprocessConfig(raw_dir="./data/kb"),
    evaluation=EvalConfig(n_samples=5),        # each query is asked 5 times
    baselines=BaselineConfig(limit=100),
    report=ReportConfig(figure_method="zero_shot"),
)
```

The run has three stages:

1. **Preprocess** (`DatasetBuilder`). It combines the 10 KB files and the 10 query files into two files:
   - `data/processed/kbs.csv`, with columns `kb_id, statement_id, statement, kind`;
   - `data/processed/queries.csv`, with columns `kb_id, qid, query, label, depth`.

   Each query keeps its `kb_id`, so it is always prompted with its own KB. Set `PreprocessConfig(run=False)` to skip this stage, or `overwrite=True` to rebuild the files.
2. **Evaluate** (`Benchmark`). Every model is run with every prompting strategy on RandKB and the baselines: zero-shot, zero-shot CoT, few-shot and few-shot CoT. Each query is asked `n_samples` times.
3. **Report** (`PaperReport`). It writes LaTeX tables and figures for the paper.

Model presets are in `src/models.py`. Copy one with `dataclasses.replace(MODELS["gpt-6-luna"], reasoning_effort="high")` to change a setting.

## Outputs

| Path | Contents |
| --- | --- |
| `exports/records/*.jsonl` | Every raw answer, per model, method and dataset; used to resume a run |
| `exports/records.csv` | One row per query and sample, with the prediction, reasoning, steps, tokens and LLM calls |
| `exports/summary.csv` | Metrics per model, method and dataset, as mean and std over samples |
| `exports/summary_by_depth.csv` | The same metrics by reasoning step |
| `exports/paper/tab_*.tex` | Tables: main accuracy, all metrics, accuracy by depth, baselines, cost |
| `exports/paper/fig_*.pdf` | Figures: accuracy, F1 and output tokens by depth, and a method comparison |

The metrics are:
- accuracy, balanced accuracy, macro F1 and per-class F1;
- TP, TN, FP and FN;
- RMSE and MAE of the predicted reasoning steps against the gold depth;
- the number of queries;
- input and output tokens and LLM calls per query.

## Repository structure

| Path | Contents |
| --- | --- |
| `run.py` | Entry point and master configuration |
| `src/config.py` | Every configuration dataclass, combined in `Config` |
| `src/models.py` | Ready-made model settings |
| `src/preprocess.py` | `DatasetBuilder`: raw KB and query files to combined CSVs |
| `src/data.py` | `load_randkb`, `load_baseline` (ProntoQA, ProofWriter, LogicNLI) |
| `src/prompts.py` | Prompting strategies, few-shot selection and answer parsing |
| `src/llm_provider.py` | One interface for OpenAI, Anthropic, Hugging Face and a mock model |
| `src/methods.py` | `PromptingSolver` and slots for NeSy methods |
| `src/metrics.py` | Metric computation and mean/std over samples |
| `src/evaluation.py` | `Evaluator` and `Benchmark` |
| `src/report.py` | `PaperReport`: tables and figures |

## Adding a NeSy method

1. Subclass `NesySolver` in `src/methods.py`, set `name`, and implement `solve(ex, sample)`.
   - Make LLM calls with `self.llm.invoke(messages)`.
   - Return a `Prediction` with the total tokens and the number of `llm_calls`.
2. Register the class in `NESY_METHODS`. The placeholders `aristotle`, `nesy_b` and `nesy_c` are already there.
3. Add its key to `Config.nesy` in `run.py`. Methods that are not implemented yet are skipped with a warning.

## Notes

- LogicNLI records have no `options` key. Their answer options come from `DEFAULT_OPTIONS` in `src/data.py`, so check that the A–D order matches your file.
- Hugging Face models run one call at a time. API models run `ModelConfig.max_workers` calls in parallel (8 by default).

## Preliminary results

These results are from the earlier five-KB pipeline (`run_eval_bal.py`), with a zero-shot prompt and one sample per query.

| Dataset | Qwen2.5 7B Accuracy | Qwen2.5 7B F1 Macro | GPT-6 Luna Accuracy | GPT-6 Luna F1 Macro |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 57.5% | 48.1% | 100.0% | 100.0% |
| 1 | 52.5% | 42.0% | 100.0% | 100.0% |
| 2 | 50.0% | 37.3% | 85.0% | 84.7% |
| 3 | 62.5% | 58.1% | 97.5% | 97.5% |
| 4 | 57.5% | 50.5% | 80.0% | 79.2% |
