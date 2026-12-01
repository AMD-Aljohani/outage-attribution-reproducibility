"""Failure mechanism vs detectability for every documented upstream outage in the archive span.

Mechanism, scope and source are coded from the provider or press documentation recorded in
attribution_validation.csv (one row per event). For each event we report the maximum D1 window statistic near
the documented start, relative to the main threshold, the episode it belongs to (if detected), and whether the
causal prediction trigger fired. Writes out/v3_mechanisms.csv and $PAPER/tab_mech.tex. Deterministic."""
import os, json
import numpy as np, pandas as pd
from episode_match import merge_runs, match_episode

OUT = os.environ.get('OUT', 'out'); PAPER = os.environ.get('PAPER', 'paper')
DELTA, PER = 10, 7
# date/time (UTC; time None = day only), event, mechanism class, scope, legacy catalogue association (not used for detection), source
EV = [
    ('2025-08-21 16:27', 'Cloudflare--AWS interconnect congestion', 'Inter-domain capacity', 'interconnect', 0, 'Cloudflare report'),
    ('2025-09-12 17:57', 'Cloudflare dashboard/API outage', 'Control plane', 'global (control plane)', None, 'Cloudflare report'),
    ('2025-10-20 06:48', 'AWS DynamoDB DNS race', 'Name resolution (DNS)', 'region (us-east-1)', 1, 'AWS post-event summary'),
    ('2025-10-29 15:45', 'Azure Front Door configuration change', 'Edge configuration', 'global edge', 2, 'Azure PIR'),
    ('2025-11-18 11:20', 'Cloudflare Bot Management feature file', 'Edge configuration', 'global edge', 3, 'Cloudflare report'),
    ('2025-12-05 08:47', 'Cloudflare configuration change', 'Edge configuration', 'global edge', 4, 'Cloudflare report'),
    ('2026-01-22 18:55', 'Microsoft 365 infrastructure', 'Platform service', 'regional (N. America)', 6, 'Microsoft service alert'),
    ('2026-02-20 17:56', 'Cloudflare BYOIP route withdrawal', 'Routing (BGP withdrawal)', 'customer prefixes', None, 'Cloudflare report'),
    ('2026-03-01 12:30', 'AWS me-central-1 physical damage', 'Physical facility', 'availability zone', 7, 'AWS status via press'),
    ('2026-05-07 23:20', 'AWS us-east-1 thermal event', 'Physical facility', 'availability zone', 8, 'AWS status via press'),
    ('2026-06-22 13:35', 'Cloudflare transit fibre cut', 'Physical (third-party fibre)', 'regional (E. N. America)', None, 'Cloudflare status page'),
    ('2026-07-16 07:45', 'AWS CloudFront VPC Origins', 'Edge configuration', 'global edge (one feature)', 9, 'AWS Health Dashboard via press'),
    ('2026-07-23 14:44', 'Azure West US route removal', 'Routing (WAN route removal)', 'region', None, 'Azure preliminary PIR'),
    ('2026-07-24 10:55', 'AWS us-west-2 border connectivity', 'Regional border routing', 'region', 10, 'AWS Health Dashboard via press'),
    ('2026-08-20 15:00', 'Google Cloud us-west1 incident', 'Regional platform (unspecified)', 'region', None, 'Google incident report'),
    ('2026-09-01 14:41', 'Google us-central1-b fabric maintenance', 'Datacenter network fabric', 'zone', None, 'Google incident report'),
    ('2026-09-16 07:50', 'Salesforce login-service exhaustion', 'Platform service', 'global (authentication)', None, 'press'),
]
Fm = pd.read_pickle(f'{OUT}/ss2_families_all.pkl'); T0 = Fm.begin.min().floor('D')
Z = np.load(f'{OUT}/ss2_obs_all.npz'); TH = json.load(open(f'{OUT}/ss2_threshold_all.json'))['threshold']
s1 = Z['D1_hetero']; thr = TH['D1_hetero']
OTHER = [d for d in Z.files if d != 'D1_hetero' and d in TH]
E_exact = merge_runs(pd.read_pickle(f'{OUT}/ss2_episodes_all.pkl'))
E = pd.read_csv(f'{OUT}/v2_episodes_all.csv').set_index('ep')
TR = pd.read_csv(f'{OUT}/v3_triggers.csv'); TR['tau'] = pd.to_datetime(TR.tau, utc=True)
idx = lambda t: int((t - T0) / pd.Timedelta(minutes=DELTA))
rows = []
for when, ev, mech, scope, _legacy_ep, src in EV:
    day_only = len(when) == 10
    t = pd.Timestamp(when, tz='UTC')
    ep = match_episode(E_exact, t)
    a, b = (t, t + pd.Timedelta(days=1)) if day_only else (t - pd.Timedelta(minutes=70), t + pd.Timedelta(hours=6))
    ja, jb = max(0, idx(a)), min(len(s1), idx(b) + 1)
    smax = float(s1[ja:jb].max())
    if ep is not None:
        # Display convention: matched episode peak (rounded in summary) or local peak, whichever is larger.
        smax = max(smax, float(E.loc[ep, 'smax']))
    trig = bool(((TR.tau >= a) & (TR.tau <= b + pd.Timedelta(hours=6))).any())
    oth = {d: float(Z[d][ja:jb].max()) / TH[d] for d in OTHER}
    rows.append(dict(**{'ratio_' + d.split('_')[0]: v for d, v in oth.items()},
                     other_detected='+'.join(d.split('_')[0] for d, v in oth.items() if v > 1),
                     date=when[:10], event=ev, mechanism=mech, scope=scope, detected=ep is not None,
                     episode=('' if ep is None else int(ep)), members=('' if ep is None else int(E.loc[ep, 'families'])),
                     ratio=smax / thr, trigger=trig, source=src))
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/v3_mechanisms.csv', index=False)
with open(f'{PAPER}/tab_mech.tex', 'w') as f:
    for r in D.itertuples():
        f.write(f"{r.date} & {r.event} & {r.mechanism} & {r.scope} & {'yes' if r.detected else 'no'} & "
                f"{r.members if r.members != '' else '--'} & {r.ratio:.2f} & {'yes' if r.trigger else 'no'}\\\\\n")
    f.write('\\bottomrule\n')
print(D.drop(columns='source').to_string())
