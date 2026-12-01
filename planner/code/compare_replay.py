"""Check invariant replay outputs while allowing equivalent witness choices."""
from pathlib import Path
import csv
import sys

old,new=map(Path,sys.argv[1:])
for f in ["capacity_sensitivity.csv","clock_semantics.json"]:
    assert (old/f).read_bytes()==(new/f).read_bytes(),f
def get(path):
    with path.open(newline="") as stream:
        return [{k:v for k,v in row.items() if k not in {"certificate","actions"}}
                for row in csv.DictReader(stream)]
assert get(old/"evidence_cases.csv")==get(new/"evidence_cases.csv")
print("Case decisions, optimal costs, capacity bounds and clock-rescan output agree.")
