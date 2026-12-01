# External time-aware evaluation (Section 8, Supplement S11)

## Contents
- `protocol/`: the frozen protocol (`PROTOCOL_frozen.json`), the baseline addendum written before the first external run, their SHA-256 digests with time stamp, and the Outages Project head commits used (`repo_commits.txt`). These files are unchanged since they were frozen; in them "R9" denotes the development study.
- `code/`: feed collection (`collect_feeds.py`), the development-study lexicon (`evidence_extract.py`, identical to `association/code/evidence_extract.py`), evaluation (`external_eval.py`), two-level scoring (`external_scoring.py`), metrics with event-level bootstrap, stress tests, naming-tier sensitivity, specificity by horizon, the effect of the code corrections, the unselected-catalogue development test, the figure, the macro and table generator, an independent verifier, and regression tests (`tests/test_external_leakage.py`).
- `output/`: text-free outputs (incident identifiers, times, labels and decisions). `before_correction/` holds the decisions produced before the implementation corrections listed in Supplement S11, used only for Table S16. Vendor incident text is not redistributed; it is re-collected from the public git histories.

## Replay
    bash replay_external.sh WORKDIR

The script first runs the regression tests. It then clones the eight Outages Project repositories used (Atlassian, AWS, ChatGPT, Cloudflare, DigitalOcean, Google Cloud, GitHub, Netlify), pins each to the commit in `repo_commits.txt`, re-collects every feed version with its commit time, reruns the evaluation and writes `numbers_external.tex`, the tables and the figure under `WORKDIR/paper`. The final step, `verify_external.py`, recomputes the provider- and record-level counts with separate code and checks them and the protocol digests. Set `FEEDS_DIR` to reuse a previous collection. CPU only; about 30 minutes on one core plus cloning time. `dev_fullfeed.py` needs the development archive used by `../association` (see the top-level README).

## Point-in-time information
Two times are kept apart for each downstream incident: the observation time (first scraper commit containing it), which is the origin of every horizon, and the vendor-stated creation time, which is used only to compute lags. At horizon h a method sees the title as first observed, the updates first observed by observation + h in their text at first observation, and the upstream records first observed by observation + h. If no update has been observed, only the title is used. Reference labels use final text and are never visible to the methods.

## Identifiers
Upstream AWS identifiers are the first 12 hex digits of SHA-256 over the JSON-encoded (service, date, summary) key, so they are identical across Python processes and runs. Statuspage and Google Cloud identifiers are the providers' own.
