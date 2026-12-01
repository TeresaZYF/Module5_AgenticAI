import sys
from tm_rules import load, run_all
from config import INPUT_FILE, OUTPUT_FILE

path = sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE
df = load(path)
alerts = run_all(df)
alerts.to_csv(OUTPUT_FILE)
print("alerts:", len(alerts))
