
import csv
import math
import random
from pathlib import Path

# Synthetic workload for pipeline testing only.
# These are NOT real cloud workload measurements.

random.seed(42)

OUTPUT = Path(__file__).resolve().parent / "synthetic_workload.csv"
ROWS = 1000

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["time_step", "workload"])

    for t in range(ROWS):
        daily_pattern = 30 * math.sin(2 * math.pi * t / 100)
        slow_trend = 0.02 * t
        noise = random.gauss(0, 5)

        # Simulated workload bursts at selected time intervals.
        burst = 25 if 250 <= t < 280 or 650 <= t < 690 else 0
        workload = max(0, 100 + daily_pattern + slow_trend + noise + burst)

        writer.writerow([t, round(workload, 3)])

print(f"Created: {OUTPUT}")
print(f"Rows: {ROWS}")
print("WARNING: Synthetic data, not real workload measurements.")
