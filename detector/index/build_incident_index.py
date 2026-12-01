"""Independent standard-library lineage check and metadata-only archive export."""
import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

HOSTED = {"statuspage.io", "instatus.com", "status.io", "betteruptime.com",
          "betterstack.com", "incident.io", "atlassian.net"}


def stamp(value):
    if value and value[:4].isdigit():
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    return None


def group(status_url, slug):
    url = status_url or ""
    host = (urlsplit(url if "://" in url else "//" + url).netloc).lower()
    names = host.split(".")
    depth = 3 if len(names) >= 3 and names[-2] in {"co", "com", "net", "org"} and len(names[-1]) == 2 else 2
    alias = ".".join(names[-depth:])
    return alias if alias and alias not in HOSTED else slug


def read_page(path):
    raw = json.loads(path.read_bytes())
    records = raw.get("incidents") or {}
    slug = raw["slug"]
    family = group(raw.get("status_url"), slug)
    watch, last = stamp(raw.get("first_watched")), stamp(raw.get("last_checked"))
    incidents = []
    backfill = 0
    for key, row in records.items():
        seen, start = stamp(row.get("first_seen")), stamp(row.get("started_at"))
        backfill += bool(seen and watch and seen <= watch + timedelta(hours=12))
        if start is None:
            continue
        status, impact = row.get("state"), row.get("impact")
        maintenance = impact == "maintenance" or status in {"maintenance", "scheduled", "in_progress"}
        incidents.append((key, start, stamp(row.get("resolved_at")), impact,
                          bool(row.get("resolved_inferred")), maintenance))
    if raw["platform"] != "statuspage":
        begin = watch
    elif backfill >= 48:
        first = min((r[1] for r in incidents if not r[-1]), default=None)
        begin = first + timedelta(seconds=1) if first else None
    else:
        begin = last - timedelta(days=400) if last else None
    return (family, slug, begin, last, incidents)


def write(st, fields, records):
    csv.writer(st, lineterminator="\n").writerow(fields)
    csv.writer(st, lineterminator="\n").writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    pages = [read_page(p) for p in sorted((args.archive / "history").glob("*.json"))]
    groups = defaultdict(list)
    for page in pages:
        groups[page[0]].append(page)
    retained, windows = [], []
    total = maintenance = 0
    for family, members in sorted(groups.items()):
        start = max((r[2] for r in members if r[2] is not None), default=None)
        end = min((r[3] for r in members if r[3] is not None), default=None)
        included = 0
        for _, slug, _, _, incidents in members:
            for key, onset, resolved, impact, inferred, scheduled in incidents:
                total += 1
                maintenance += scheduled
                if not scheduled and start and end and start <= onset <= end:
                    retained.append((family, slug, key, onset.isoformat(),
                                     resolved.isoformat() if resolved else "", impact, int(inferred)))
                    included += 1
        windows.append((family, start.isoformat() if start else "", end.isoformat() if end else "",
                        len(members), included))
    assert len(set((r[1], r[2]) for r in retained)) == len(retained)
    with (args.output / "incidents.csv.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
                write(stream, ["family", "slug", "source_id", "reported_start_utc",
                               "resolved_utc", "impact", "resolved_inferred"], retained)
    with (args.output / "family_windows.csv").open("w", newline="") as stream:
        write(stream, ["family", "window_start_utc", "window_end_utc", "pages", "included_incidents"], windows)
    result = dict(pages=len(pages), families=len(groups), parsed_records=total,
                  excluded_maintenance=maintenance, excluded_window=total-maintenance-len(retained),
                  retained=len(retained), retained_families=len({r[0] for r in retained}))
    (args.output / "lineage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
