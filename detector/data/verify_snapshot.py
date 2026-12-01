"""Verify exact input set and byte hashes for the pinned raw incident archive."""
import argparse, hashlib, json, re
from pathlib import Path

def verify(root, manifest):
    root=Path(root); manifest=Path(manifest)
    expected={}
    for line in manifest.read_text().splitlines():
        m=re.fullmatch(r'([0-9a-f]{64})  (history/[^/]+\.json|LICENSE)',line)
        if not m or m[2] in expected: raise ValueError('Invalid or duplicate manifest row: '+line)
        expected[m[2]]=m[1]
    if not expected: raise ValueError('Empty manifest')
    actual={f.relative_to(root).as_posix() for f in (root/'history').glob('*.json')}
    if 'LICENSE' in expected and ((root/'LICENSE').exists() or (root/'LICENSE').is_symlink()): actual.add('LICENSE')
    missing=sorted(set(expected)-actual); extra=sorted(actual-set(expected))
    corrupt=[]; checked=0
    for name in sorted(actual & set(expected)):
        p=root/name
        if p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected[name]: corrupt.append(name)
        else: checked+=1
    return dict(expected=len(expected),checked=checked,missing=missing,extra=extra,corrupt=corrupt,passed=not(missing or extra or corrupt))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('--manifest',default=str(Path(__file__).with_name('MANIFEST_history.sha256'))); p.add_argument('--output'); a=p.parse_args(); result=verify(a.root,a.manifest)
    s=json.dumps(result,indent=2)+'\n'; print(s,end='')
    if a.output: Path(a.output).write_text(s)
    raise SystemExit(0 if result['passed'] else 1)
