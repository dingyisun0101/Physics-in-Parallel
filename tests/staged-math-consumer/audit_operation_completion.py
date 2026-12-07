#!/usr/bin/env python3
"""Verify the preserved operation routes and the approved new family surface without numerical execution."""
from pathlib import Path
import collections
import json
import re

ROOT=Path(__file__).resolve().parents[2]
def main():
    """Compare static routes with the immutable reviewed baseline inventory, not generated numerical output."""
    contract=json.loads((ROOT/'tests/staged-math-consumer/operation_completion_catalog.json').read_text())
    paths=sorted((ROOT/'crates/staged-math/src').rglob('operation_completion.rs'))
    actual=collections.Counter()
    for path in paths:
        for method in re.findall(r'\bwriter\.([a-z_]+)(?:::<[^;]*?>)?\s*\(',path.read_text()):
            actual[method]+=1
    assert dict(sorted(actual.items()))==contract['baseline_completion_counts'], 'a pre-review source/destination route was removed or duplicated'
    descriptions=(ROOT/'crates/staged-math/src/destination/descriptions.rs').read_text()
    families=set(re.findall(r'\bfn ([a-z_]+)(?:<[^;]*?>)?\(',descriptions))
    expected=set(actual)|set(contract['approved_geometry_families'])
    assert families==expected,(families-expected,expected-families)
    root=(ROOT/'crates/staged-math/src/lib.rs').read_text()
    assert re.search(r'pub\(crate\) use destination::\{ResultWriter, WriteResultTo\}',root)
    assert not re.search(r'^pub use [^;]*\b(?:ResultWriter|WriteResultTo)\b',root,re.M)
    print(json.dumps({'status':'pass','preserved_completion_cases':sum(actual.values()),'preserved_operation_families':len(actual),'approved_new_geometry_families':contract['approved_geometry_families'],'scope':'static public grammar and typed completion routing; no numerical execution'},indent=2))
if __name__=='__main__':main()
