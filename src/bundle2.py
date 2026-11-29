from pathlib import Path

files = ["reports/quantile_results.txt", "reports/cv_results.txt",
         "reports/tuning_results.txt"]
parts = []
for f in files:
    p = Path(f)
    parts.append(f"\n===== {f} =====\n" +(
        p.read_text(encoding="utf-8") if p.exists()
        else "MISSING: this script did not finish "))
err = Path("reports/errors.txt")
if err.exists():
    tail = "\n".join(err.read_text(encoding="utf-8", errors="replace")
                     .splitlines()[-40:])
    parts.append("\n===== last lines of errors.txt =====\n" + tail)
Path("reports/results_summary_2.txt").write_text("\n".join(parts), encoding="utf-8")
print("Done. Open reports/results_summary_2.txt")