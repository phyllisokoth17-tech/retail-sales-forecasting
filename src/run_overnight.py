import subprocess
import sys
import time
from pathlib import Path

jobs = [("all_stores", "src/all_stores.py"), ("tune_lomg", "src/tune_long.py")]
parts = []
for name, path in jobs:
    t = time.time()
    long_path = Path(f"reports/log_{name}.txt")
    with open(long_path, "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, path], stdout=log,
                           stderr=subprocess.STDOUT)
    mins = (time.time() - t) / 60
    print(name, "exit code", r.returncode, f"{mins:.0f} min", flush=True)
    tail = "\n". join(long_path.read_text(encoding="utf-8",
                                          errors="replace").splitlines()[-40:])
    parts.append(f"===== {name} (exit {r.returncode}, {mins:.0f} min) =====\n{tail}")

for f in ["reports/all_stores_results.csv", "reports/tuning_long_results.txt"]:
    p = Path(f)
    parts.append("f===== {f} =====\n" +
                 (p.read_text(encoding="utf-8") if p.exists() else "MISSING"))
Path("reports/overnoght_summary.txt").write_text("\n\n".join(parts),
                                                     encoding="utf-8")
print("Done. Open reports/overnight_summary.txt")