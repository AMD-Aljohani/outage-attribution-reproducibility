"""Pre-registered sensitivity: attr and cause naming tiers at 60 min and final."""
import sys, pandas as pd
FEEDS = sys.argv[1] if len(sys.argv) > 1 else "out/feeds"
sys.argv = [sys.argv[0], FEEDS, "out/PROTOCOL_frozen.json", "out/external"]
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import external_stress as S, external_eval as E
down, U, up, cover = E.load(); ref = pd.read_csv("out/external/reference.csv")
rows = []
for tier in ["mention", "attr", "cause"]:
    for h in [60, "final"]:
        rows += S.summ(E.run(down, U, up, ref, horizons=[h], tier=tier), f"tier={tier}, h={h}")
R = pd.DataFrame(rows); R.to_csv("out/external/tiers.csv", index=False); print(R.to_string())
