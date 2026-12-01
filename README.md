# Certified Timing Bounds and Evidence-Qualified Outage Association

**Reproducibility artefact**

Companion to *When Can Public Status Reports Attribute a Correlated Outage? Certified Timing Bounds and Evidence-Qualified Association*.

Authors: Abdulaziz M. D. Aljohani ([ORCID](https://orcid.org/0009-0008-6741-3105)) and Khaled M. Alhawiti ([ORCID](https://orcid.org/0009-0005-4529-1301)), University of Tabuk, Saudi Arabia.

This repository contains the analytical code, derived datasets, frozen protocols, reference outputs and replay scripts. The manuscript, supplementary manuscript, their narrative LaTeX sources, and internal author reports are intentionally excluded. Generated numerical macros, tables and standalone figures are retained as reproducibility references, not as a manuscript. The scientific code, parameters and data are unchanged from the verified submission artefact.

Everything runs on a CPU with no paid service. Replay duration depends on the machine and data access. Full Monte Carlo regeneration and external feed acquisition are separate from the quick replay.

## Quick replay

```bash
python -m pip install -r requirements.txt            # Python 3.12 or 3.13
git clone https://github.com/APVentureEngine/vendor-status-watch archive
git -C archive checkout d43c5dfbfd8ba9f7d76ed58a20180eb411bc3f41
bash replay.sh archive
```

`replay.sh` performs six steps and stops at the first mismatch:

1. **Archive integrity and detector replay.** It verifies the SHA-256 digests of all 822 history files and the licence. It then rebuilds observation windows, episodes, the time-ordered trigger and all detector-level numbers, and compares 345 numeric macros and 4 tables byte for byte. Stored calibration samples are reused.
2. **Evidence features and association study.** It regenerates the text-free evidence features, the 24 clusters, the 20-record catalogue, method decisions, sensitivity, omission and density tests, and compares every output with `association/output/`.
3. **Reference numbers and tables.** It regenerates `reference_outputs/numbers_study.tex` and the generated tables and compares them byte for byte.
4. **Independent checks** (`association/code/verify_study.py`). These include brute-force timing roles, the non-maximal proposition on random instances, rule invariants over 180 configurations, rerun determinism and quoted facts.
5. **Timing-certificate suite** (`certificates/`). This covers 512 fixed graphs, 144 grid instances with 432 group extrema, 100 exhaustive 4×4 comparisons, 360 two-world checks and 22 exact-arithmetic certificates.
6. **Conditional evidence-planner suite** (`planner/`). This covers 196 exhaustive optimisation checks and exact certificate checks.

## Directory map

| Directory | Contents | Used in |
|---|---|---|
| `detector/` | Archive fetch and digest tools (`data/`), detector and secondary analyses (`code/`), stored calibration samples (`results/`), text-free incident index (`index/`), reference numbers (`reference/`) | Section 3; Supplement S1, S2, S7 |
| `association/` | Evidence extraction, catalogue, association study, figures, numbers, tables, independent checks; all outputs | Sections 3, 5–7; Supplement S8 |
| `certificates/` | Timing-certificate solver and exhaustive verifiers | Section 4; Supplement S4 |
| `bounds/` | Synthetic validation of timing bounds and coincidence references (`catalogue_audit/`), scale benchmark and detector-window sensitivity (`scale/`) | Supplement S3, S4, S9 |
| `later_archive/` | Timing-only audit of the later World Outage Ledger period | Supplement S6 |
| `planner/` | Minimum-cost evidence planner (conditional extension) | Supplement S5 |
| `reference_outputs/` | Generated numerical macros, standalone tables and figures for verification (no manuscript or supplement source) | — |
| `external/` | Frozen protocol, external evaluation code, tests and derived outputs | Section 8; Supplement S11 |

## Not rerun by `replay.sh`

- **Full detector Monte Carlo** (`detector/run_all.sh`, about 4 CPU hours). It regenerates the stored calibration, validation and power samples from their seeds.
- **Later-archive download** (`later_archive/code/replay.sh`, `planner/replay.sh`). These need network access to the pinned HuggingFace revision of the World Outage Ledger. Both scripts check the file hashes before use.
- **Synthetic bound validation** (`bounds/catalogue_audit/verify_alignment.py`). It runs separately: `cd bounds/catalogue_audit && python3 verify_alignment.py` passes 1,222 checks.

## Main artefact: `association/output/`

| File | One row per | Key fields |
|---|---|---|
| `catalogue.csv` | upstream record | provider(s), onset interval, mechanism, documentation tier, selection channel (`index`/`legacy`), source URL |
| `clusters.csv` | disclosure cluster | window, members, naming counts per provider and tier, uncatalogued names, text labels |
| `episode_members.csv` | detected-episode member family | evidence flags per tier, region tokens, incident identifiers, source IDs (`slug/id`) |
| `incident_features.csv.gz` | retained disclosure (16,182) | source ID, time, impact, all evidence flags |
| `benchmark_pairs.csv` | timing-compatible cluster–record pair | timing role, support and competitor counts per tier, evidence label |
| `methods.csv` | cluster | decisions of point matching, certified timing, naming and the combined rule |
| `events_text.csv`, `delays.csv` | record × provider × tier / naming family | naming counts with baseline tail ranks; disclosure lags |
| `sensitivity.csv`, `omission.csv`, `density.csv` | configuration / test | radius, band, clock and tier sweeps; omission and decoy stress tests |
| `manual_audit.csv` | sampled disclosure | manual judgement of the naming rule (65 disclosures) |

Vendor incident text is not redistributed. Every feature can be recomputed from the pinned archive using the source identifiers. The archive is MIT-licensed by its authors.

## External time-aware evaluation (added in this version)

`external/` holds the frozen protocol, code and text-free outputs of the external evaluation on the Outages Project status-feed histories (manuscript Section 8, Supplement S11). Run `bash external/replay_external.sh WORKDIR`; see `external/README.md`. It is separate from `replay.sh` because it needs network access to GitHub and about 30 minutes of CPU time.


## Verify the distributed files and stored external results

From the repository root on Linux or WSL2:

```bash
sha256sum -c SHA256SUMS.txt
python -m pip install -r requirements.txt
bash verify_stored.sh
```

The stored-result check runs the nine external regression tests and independently checks the supplied external counts and protocol digests against the generated reference macros. It does not re-acquire raw histories or rerun the entire study. The main replay compares numerical outputs without compiling any manuscript.

## Data sources and permissions

- Development histories: [Vendor Status Watch](https://github.com/APVentureEngine/vendor-status-watch), pinned to `d43c5dfbfd8ba9f7d76ed58a20180eb411bc3f41`.
- External histories: [Outages Project](https://github.com/outages), pinned commits listed in `external/protocol/repo_commits.txt`.
- Later timing-only audit: [World Outages Ledger](https://huggingface.co/datasets/Lilambd/world-outages-ledger); the acquisition script checks the pinned data hashes.

Raw vendor prose is not bundled. Third-party sources remain subject to their respective terms. No new software or data license is asserted by this repackaging.
