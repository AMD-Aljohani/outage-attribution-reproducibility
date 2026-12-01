"""Automated reproduction check. All reported quantities come from seeded computations, so the check is
EXACT: every generated macro string and table must match. Figure existence is checked; PDF byte hashes are optional because rendering libraries vary.
Usage: check_numbers.py SUBMITTED_PAPER_DIR REGENERATED_PAPER_DIR"""
import re, sys, os, hashlib
A, B = sys.argv[1], sys.argv[2]
def load(p): return dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', open(p).read()))
a, b = load(os.path.join(A, 'numbers.tex')), load(os.path.join(B, 'numbers.tex'))
bad = [(k, v, b.get(k, 'MISSING')) for k, v in a.items() if b.get(k) != v]
tabs = ['tab_valid.tex', 'tab_power.tex', 'tab_episodes.tex', 'tab_mech.tex']
figs = [os.path.join('figs', f) for f in ('fig_power.pdf', 'fig_timeline.pdf', 'fig_recur.pdf', 'fig_pred.pdf', 'graphical_abstract.pdf')]
missing = [f for f in figs if not os.path.isfile(os.path.join(B,f))]
if os.environ.get('STRICT_FIGURE_BYTES') == '1': tabs += figs
tabs = [t for t in tabs if os.path.exists(os.path.join(A, t))]
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
tbad = [t for t in tabs if not os.path.isfile(os.path.join(B,t)) or h(os.path.join(A, t)) != h(os.path.join(B, t))]
print(f'{len(a)} macros checked (exact), {len(bad)} mismatches; {len(tabs)} tables and figures checked (SHA-256), {len(tbad)} mismatches')
for x in bad: print('  macro', *x)
for t in tbad: print('  table', t)
print('Missing regenerated figures:', missing)
sys.exit(1 if (bad or tbad or missing) else 0)
