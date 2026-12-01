"""Optional exploratory delay audit. Uses exact merged episode boundaries and
only retained incidents in the episode. No delay estimate is reported;
rerun against the frozen source before using these exploratory statistics."""
import os, json
import numpy as np, pandas as pd
from episode_match import merge_runs, match_episode

def member_delays(inc, episode, onset):
    members = inc[(inc.start >= episode.t0) & (inc.start < episode.t1)]
    # First in-episode post at/after upstream onset. Members whose only post is
    # before onset are excluded, not assigned a negative reporting delay.
    first = members[members.start >= onset].groupby('family').start.min()
    return len(set(members.family)), (first-onset).dt.total_seconds().to_numpy()/60

def main():
    out = os.environ.get('OUT', 'out')
    inc = pd.read_pickle(f'{out}/ss2_inc_all.pkl')
    episodes = merge_runs(pd.read_pickle(f'{out}/ss2_episodes_all.pkl'))
    cat = pd.read_csv(f'{out}/attribution_validation.csv')
    summary = pd.read_csv(f'{out}/v2_episodes_all.csv').set_index('ep')
    rows, all_delays = [], []
    for r in cat.dropna(subset=['documented_start_utc']).itertuples():
        onset = pd.Timestamp(f'{r.date_utc} {r.documented_start_utc}', tz='UTC')
        ep = match_episode(episodes, onset)
        if ep is None: continue
        n, d = member_delays(inc, episodes.loc[ep], onset)
        assert n == summary.loc[ep, 'families'] and len(d) <= n
        rows.append(dict(ep=ep, members=n, included=len(d), excluded_pre_onset_only=n-len(d),
                         median=float(np.median(d)) if len(d) else None))
        all_delays.extend(d.tolist())
    res = dict(episodes=rows, included=len(all_delays), median=float(np.median(all_delays)) if all_delays else None,
               estimand='first retained in-episode disclosure at or after documented onset; not pure reporting lag')
    with open(f'{out}/r6_exploratory_delays.json','w') as f: json.dump(res,f,indent=2)
    print(json.dumps(res,indent=2))
if __name__ == '__main__': main()
