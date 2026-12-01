"""Regression tests for point-in-time information in the external evaluation.
Run: python3 code/tests/test_external_leakage.py PROTOCOL_JSON   (exits non-zero on failure)."""
import os, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
PROTO = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "out" / "PROTOCOL_frozen.json")
sys.argv = [sys.argv[0], tempfile.mkdtemp(), PROTO, tempfile.mkdtemp()]
sys.path.insert(0, str(HERE))
import external_eval as E  # noqa: E402

T = lambda s: pd.Timestamp(s, tz="UTC")


def incident(iid="d1", created="2024-01-01 10:00", seen="2024-01-01 10:05", name="Elevated errors", final_name=None):
    return pd.Series(dict(incident=iid, source="netlify", name=name, final_name=final_name or name,
                          created_at=T(created), seen=T(seen), resolved_at=pd.NaT))


def updates(rows):
    U = pd.DataFrame(rows, columns=["incident", "created", "seen", "body_first", "body_last"])
    E.UG.clear()
    return U


def record(iid, prov, lo, seen):
    return dict(incident=iid, provider=prov, lo=T(lo), hi=T(lo), end=T(lo) + pd.Timedelta(hours=1), seen=T(seen))


def run_one(d, U, up, horizons):
    ref = pd.DataFrame([dict(incident=d.incident, label="negative", provider="", verified_records="")])
    E.UG.clear()
    return E.run(pd.DataFrame([d]), U, pd.DataFrame(up), ref, horizons=horizons).set_index("horizon")


def test_no_fallback_to_future_update():
    d = incident(seen="2024-01-01 10:05")
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 12:00"), "Caused by an AWS outage", "Caused by an AWS outage")])
    for h in (0, 30, 60):
        txt, cut = E.text_at(d, U, h)
        assert "AWS" not in txt, (h, txt)
        assert cut == d.seen + pd.Timedelta(minutes=h)
    assert "AWS" in E.text_at(d, U, 120)[0]


def test_delayed_first_observation_sets_origin():
    d = incident(created="2024-01-01 10:00", seen="2024-01-01 13:00")
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 13:00"), "Due to an AWS issue", "Due to an AWS issue")])
    txt, cut = E.text_at(d, U, 0)
    assert cut == T("2024-01-01 13:00") and "AWS" in txt
    up = [record("a1", "AWS", "2024-01-01 09:50", "2024-01-01 12:30"), record("a2", "AWS", "2024-01-01 09:55", "2024-01-01 13:20")]
    D = run_one(d, U, up, [0, 30])
    assert D.loc["0", "combined"] == "a1", D.loc["0"].to_dict()           # a2 not yet observed at the origin
    assert D.loc["30", "combined"] == "provider:AWS", D.loc["30"].to_dict()  # both observed: provider only


def test_delayed_update():
    d = incident()
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 10:05"), "Investigating", "Investigating"),
                 ("d1", T("2024-01-01 10:30"), T("2024-01-01 11:40"), "Root cause: Cloudflare outage", "Root cause: Cloudflare outage")])
    assert "Cloudflare" not in E.text_at(d, U, 60)[0]
    assert "Cloudflare" in E.text_at(d, U, 120)[0]


def test_edited_text_uses_first_observed_body():
    d = incident()
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 10:05"), "We are investigating", "Caused by a Google Cloud outage")])
    assert "Google" not in E.text_at(d, U, 120)[0]
    assert "Google" in E.text_at(d, U, "final")[0]


def test_missing_updates_title_only():
    d = incident(name="AWS us-east-1 degradation affecting builds")
    U = updates([])
    txt, cut = E.text_at(d, U, 0)
    assert txt.strip() == d["name"] and cut == d.seen


def test_inconsistent_timestamp_ordering_uses_observation_time():
    d = incident(created="2024-01-01 10:00", seen="2024-01-01 10:05")
    U = updates([("d1", T("2023-12-31 09:00"), T("2024-01-01 12:00"), "early stated, late observed: AWS", "x"),
                 ("d1", T("2024-01-02 09:00"), T("2024-01-01 10:05"), "late stated, early observed", "x")])
    txt, _ = E.text_at(d, U, 60)
    assert "late stated, early observed" in txt and "AWS" not in txt


def test_upstream_record_observed_after_cutoff_is_invisible():
    d = incident()
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 10:05"), "Due to an AWS outage", "Due to an AWS outage")])
    up = [record("a1", "AWS", "2024-01-01 09:55", "2024-01-01 11:30")]
    D = run_one(d, U, up, [60, 120])
    assert D.loc["60", "combined"] is None and D.loc["60", "point"] is None
    assert D.loc["120", "combined"] == "a1"


def test_uncatalogued_name_forces_abstention_but_not_self_name():
    d = incident()
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 10:05"), "Due to an AWS outage and an issue with Fastly", "")])
    up = [record("a1", "AWS", "2024-01-01 09:55", "2024-01-01 10:00")]
    assert run_one(d, U, up, [0]).loc["0", "combined"] is None
    d2 = incident(); d2["source"] = "github"
    U = updates([("d1", T("2024-01-01 10:00"), T("2024-01-01 10:05"), "GitHub Actions degraded due to an AWS outage", "")])
    ref = pd.DataFrame([dict(incident="d1", label="negative", provider="", verified_records="")])
    E.UG.clear()
    assert E.run(pd.DataFrame([d2]), U, pd.DataFrame(up), ref, horizons=[0]).combined.iloc[0] == "a1"


def test_aws_identifier_stable_across_processes():
    code = ("import sys; sys.argv=['x','/nonexistent','/tmp']; sys.path.insert(0, %r); "
            "import collect_feeds as C; print(C.stable_id(('EC2 (N. Virginia)', '1638896400', 'Increased errors')))" % str(HERE))
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": s}).stdout.strip() for s in ("1", "2", "random")}
    assert len(outs) == 1 and len(next(iter(outs))) == 12, outs


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f(); print("PASS", k)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", k, repr(e))
    sys.exit(1 if fails else 0)
