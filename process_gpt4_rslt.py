from src import PaperReport, ReportConfig, export_excel, load_records, progress

OUT_DIR = "./exports/w50"
N_SAMPLES = 5
COMPLETE_ONLY = False
MAKE_PAPER_TABLES = True

records = load_records(OUT_DIR, n_samples=N_SAMPLES, complete_only=COMPLETE_ONLY)
print(progress(records).to_string(index=False))

path = export_excel(records, f"{OUT_DIR}/results.xlsx")
print(f"Wrote {path}")

if MAKE_PAPER_TABLES:
    PaperReport(ReportConfig(out_dir=f"{OUT_DIR}/paper")).build(records)

print("END")