import warnings
from dotenv import load_dotenv

from src import (
    GROUP,
    MODELS,
    Config,
    DataConfig,
    EvalConfig,
    Evaluator,
    Methods,
    Prompt,
    Report,
    build_randkb,
    load_baseline,
    load_randkb,
    summarize,
)

warnings.filterwarnings("ignore")
load_dotenv()

OUT = "./exports/w53/families"
cfg = Config(
    models=[
        MODELS["llama3.1-8b"],
        MODELS["qwen3-8b"],
        MODELS["qwen2.5-7b"],
        # MODELS["gpt-4.1-nano"],
        # MODELS["gpt-5.5-luna"],
        # MODELS["gpt-6-luna"],
        # MODELS["claude-haiku-4-5"],
        # MODELS["claude-haiku-5-5"],
        # MODELS["llama4-scout-17B"],
        # MODELS["gemma-3-12b"],
    ],
    prompts=[Prompt(method=Methods.ZERO_SHOT)],
    data=DataConfig(
        raw_dir="./data/kb",
        baselines=("ProntoQA", "ProofWriter"),
        # raw_dir="./data/kb", baselines=("ProntoQA", "ProofWriter", "LogicNLI") # TODO: error with logicNLI
    ),
    evaluation=EvalConfig(out_dir=OUT, n_samples=5),
)

build_randkb(cfg.data)
examples = load_randkb(cfg.data, limit_per_kb=cfg.evaluation.limit_per_kb)
for name in cfg.data.baselines:
    examples += load_baseline(cfg.data, name)

records = Evaluator(cfg.evaluation).run(cfg.models, cfg.prompts, examples)

report = Report(f"{cfg.evaluation.out_dir}/paper")
report.excel(records)
summary = summarize(records)
by_depth = summarize(records[records.family == "randkb"], GROUP + ("depth",))
report.table(
    summary,
    rows="model",
    cols="dataset",
    name="tab_families",
    caption="Zero-shot accuracy (\\%) of each model on RandKB and the baselines, mean $\\pm$ std over samples.",
)
report.table(
    by_depth,
    rows="model",
    cols="depth",
    name="tab_families_depth",
    caption="Zero-shot accuracy (\\%) on RandKB by proof depth (number of queries in brackets).",
)
report.depth_figure(
    by_depth, series="model", name="fig_families_depth", title="RandKB, zero-shot"
)
report.cost_table(records, name="tab_families_cost")
print("END")
