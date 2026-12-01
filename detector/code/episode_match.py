"""Shared deterministic episode timing rules; no manually assigned detection flags."""
import pandas as pd

def merge_runs(runs, gap_minutes=60):
    rows = []
    for r in runs.sort_values('t0').itertuples(index=False):
        q = {'t0': r.t0, 't1': r.t1, 'smax': r.smax}
        if rows and q['t0'] - rows[-1]['t1'] < pd.Timedelta(minutes=gap_minutes):
            rows[-1]['t1'] = max(rows[-1]['t1'], q['t1'])
            rows[-1]['smax'] = max(rows[-1]['smax'], q['smax'])
        else: rows.append(q)
    return pd.DataFrame(rows).rename_axis('ep')

def from_summary(summary):
    # All scan-window boundaries lie on the 10-minute grid. A duration rounded
    # to 0.1 h uniquely identifies its grid length (rounding error <=3 min).
    a = pd.to_datetime(summary.start, utc=True)
    minutes = (summary.span_h * 6).round().astype(int) * 10
    return pd.DataFrame({'t0': a, 't1': a + pd.to_timedelta(minutes, unit='min'),
                         'smax': summary.smax, 'ep': summary.ep}).set_index('ep')

def match_episode(episodes, onset):
    # Onset must be inside the episode or no more than six hours before it.
    matches = episodes[(episodes.t0 <= onset + pd.Timedelta(hours=6)) & (onset < episodes.t1)]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous temporal match at {onset}: {matches.index.tolist()}')
    return None if matches.empty else int(matches.index[0])
