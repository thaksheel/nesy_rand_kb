import pandas as pd

from src import Evaluator, Report

EXPERIMENTS = ["./exports/families", "./exports/prompting", "./exports/finetune"]

frames = []
for out_dir in EXPERIMENTS:
    records = Evaluator.load_records(out_dir)
    records["experiment"] = out_dir.rstrip("/").split("/")[-1]
    frames.append(records)
records = pd.concat(frames, ignore_index=True)
print(records.groupby(["experiment", "model", "method", "dataset"]).size().to_string())

report = Report("./exports/paper")
report.excel(records, name="all_results")
print(
    report.cost_table(
        records, name="tab_cost_all", by=["experiment", "model", "method"]
    ).to_string()
)
print("END")
