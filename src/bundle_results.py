import subprocess
import sys
from pathlib import Path

jobs = [
    ("readme_tables.py", [sys.executable, "src/readme_tables.py"]),
    ("wrmsse.py", [sys.executable, "src/wrmsse.py"]),
    ("error_breakdown.py", [sys.executable, "src/error_breakdown.py"]),
    ("inventory_v2.py", [sys.executable, "src/inventory_v2.py"]),
    ("store_charts.py", [sys.executable, "src/store_charts.py"]),
    ("pytest", [sys.executable, "-m", "pytest", "tests", "-q"]),
    ("git log", ["git", "log", "--oneline"]),
]

parts = []
for name, cmd in jobs:
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    parts.append(f"\n===== {name} (exit code {r.returncode}) =====\n{r.stdout}")
    if r.returncode != 0:
        tail = "\n".join(r.stderr.splitlines()[-25:])
        parts.append(f"--- last lines of error ---\n{tail}")

store = Path("reports/store_results.csv")
if store.exists():
    parts.append("\n===== store_results.csv =====\n" + store.read_text())

Path("reports/results_summary.txt").write_text("\n".join(parts), encoding="utf-8")
print("Done. Open reports/results_summary.txt")