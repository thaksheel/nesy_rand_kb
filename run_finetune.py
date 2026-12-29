import warnings
from dataclasses import replace

import numpy as np
from dotenv import load_dotenv

from src import (
    MODELS,
    DataConfig,
    EvalConfig,
    Evaluator,
    FinetuneConfig,
    Methods,
    Prompt,
    Report,
    build_randkb,
    finetune,
    load_baseline,
    load_randkb,
    split_train_test,
    summarize,
)

warnings.filterwarnings("ignore")
load_dotenv()

base = MODELS["qwen2.5-7b"]
data = DataConfig(raw_dir="./data/kb", baselines=("ProntoQA", "ProofWriter"))
ft = FinetuneConfig(out_dir="./exports/finetune/adapters", test_frac=0.3, epochs=2)
evaluation = EvalConfig(out_dir="./exports/finetune", n_samples=5)

build_randkb(data)
datasets = {"RandKB": load_randkb(data)}
for name in data.baselines:
    datasets[name] = load_baseline(data, name)

splits = {
    name: split_train_test(exs, ft.test_frac, ft.seed) for name, exs in datasets.items()
}
n_train = ft.max_train_examples or min(len(train) for train, _ in splits.values())
test = [e for _, part in splits.values() for e in part]
for name, (train, part) in splits.items():
    print(
        f"{name}: {len(train)} train, {len(part)} test, training on {min(n_train, len(train))}"
    )

models = [base]
for name, (train, _) in splits.items():
    keep = np.random.default_rng(ft.seed).permutation(len(train))[:n_train]
    adapter = finetune(ft, base, [train[i] for i in sorted(keep)], name)
    models.append(replace(base, name=f"{base.name} FT-{name}", adapter_path=adapter))

records = Evaluator(evaluation).run(models, [Prompt(method=Methods.ZERO_SHOT)], test)

report = Report(f"{evaluation.out_dir}/paper")
report.excel(records)
report.table(
    summarize(records),
    rows="model",
    cols="dataset",
    name="tab_finetune",
    bold_best=False,
    caption=f"Zero-shot accuracy (\\%) on each test split of {base.name} without fine-tuning and "
    "after fine-tuning on each training split, mean $\\pm$ std over samples.",
)
print("END")
