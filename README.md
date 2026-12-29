# Neuro-Symbolic LLM Benchmark

This repository evaluates LLMs on RandKB, a benchmark of random Datalog knowledge bases built to be hard to answer from memorization. It also evaluates them on three established benchmarks: ProntoQA, ProofWriter and LogicNLI. Models run through the OpenAI and Anthropic APIs or locally with Hugging Face Transformers. Every call runs one at a time, and each answer is saved as soon as it arrives.

## Quick start

1. Install the requirements: `pip install -r requirements.txt`.
2. Put your tokens in `.env`: `OPENAI_TOKEN`, `ANTHROPIC_TOKEN`, `HF_TOKEN`.
3. Place the data:

   ```
   data/kb/rand_kb1.txt ... rand_kb10.txt     # knowledge bases
   data/kb/queries1.txt ... queries10.txt     # [atom], YES|NO, depth.
   data/baselines/<name>/dev.json             # ProntoQA, ProofWriter, LogicNLI (Logic-LM format)
   data/reference.txt                         # optional reasoning example for CoT prompts
   ```

4. Dry run without API calls: set `models=[MODELS["mock"]]` and `limit_per_kb=5` in a run file, then run it.
5. Run an experiment, e.g. `python run_families.py`. If it stops, run it again; it continues from the last saved answer.

## Experiments

| Run file | What it does | Output folder |
| --- | --- | --- |
| `run_families.py` | Zero-shot accuracy of several model families (GPT, Claude, Qwen, Gemma) on RandKB and the baselines, plus RandKB accuracy by proof depth | `exports/families` |
| `run_prompting.py` | GPT-6-luna with zero-shot, zero-shot CoT, few-shot and few-shot CoT; aggregate accuracy and RandKB accuracy by depth | `exports/prompting` |
| `run_finetune.py` | QLoRA fine-tuning of Qwen2.5-7B on each dataset's training split; the base model and each fine-tuned model are tested on every test split | `exports/finetune` |
| `run_report.py` | Performance and cost (tokens, time, USD) over all experiments | `exports/paper` |

Each experiment writes the following to its output folder:
- `records/*.jsonl`: every raw answer;
- `paper/results.xlsx`, with the sheets `summary`, `by_depth` and `records`;
- `.tex` tables and `.csv` copies;
- `.pdf` figures.

**Fine-tuning splits.** RandKB is split by KB, so no KB appears in both training and test. Its queries share constants within a KB, so a split by query would leak answers. The baselines are split by problem. Every dataset trains on the same number of examples: the size of its smallest training split.

## Thinking

`Prompt.thinking` decides whether a model may reason before it answers. By default, thinking is on for the chain-of-thought methods and off for the others.

With thinking off:
- **Qwen3 and later** get `enable_thinking=False` in their chat template, so the zero-shot output is the JSON answer only.
- **OpenAI reasoning models** get `ModelConfig.no_thinking_effort`, which is `"none"` by default. Set it to `None` to keep the model's default effort.
- **Claude** gets no extended thinking.

## Code

| File | Contents |
| --- | --- |
| `src/config.py` | `ModelConfig`, `DataConfig`, `EvalConfig`, `FinetuneConfig`, `Config` |
| `src/models.py` | Model presets; fill in `price_in` and `price_out` (USD per million tokens) for the cost columns |
| `src/data.py` | `build_randkb`, `load_randkb`, `load_baseline`, `split_train_test` |
| `src/prompts.py` | `Prompt`, `PromptBuilder`, `parse_response` |
| `src/llm.py` | `LLM`: one sequential interface for OpenAI, Anthropic, Hugging Face and a mock model |
| `src/evaluation.py` | `Evaluator.run` and `Evaluator.load_records` |
| `src/metrics.py` | `summarize`: every metric as mean ± std over samples |
| `src/report.py` | `Report`: Excel, LaTeX tables, depth figures and the cost table |
| `src/finetune.py` | `finetune`: QLoRA training loop |

The metrics are:
- accuracy, balanced accuracy, macro and per-class F1;
- TP, TN, FP and FN;
- RMSE and MAE of the reported reasoning steps against the gold depth;
- unparsed answers;
- input, output and reasoning tokens, seconds and USD per query.
