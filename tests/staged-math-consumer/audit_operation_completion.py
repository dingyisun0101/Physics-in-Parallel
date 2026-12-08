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
    # The review corrects terminology without changing any numerical route.
    expected_counts={('bilinear_pairing' if name=='bilinear_inner_product' else name):count
                     for name,count in contract['baseline_completion_counts'].items()}
    assert dict(sorted(actual.items()))==expected_counts, 'a pre-review source/destination route was removed or duplicated'
    descriptions=(ROOT/'crates/staged-math/src/destination/descriptions.rs').read_text()
    families=set(re.findall(r'\bfn ([a-z_]+)(?:<[^;]*?>)?\(',descriptions))
    expected=set(actual)|set(contract['approved_geometry_families'])
    assert families==expected,(families-expected,expected-families)
    root=(ROOT/'crates/staged-math/src/lib.rs').read_text()
    assert re.search(r'pub\(crate\) use destination::\{ResultWriter, WriteResultTo\}',root)
    assert not re.search(r'^pub use [^;]*\b(?:ResultWriter|WriteResultTo)\b',root,re.M)
    # Intrinsic Real inference forwards all supported source forms to the same
    # explicit-codomain implementation; do not inflate the frozen route count.
    intrinsic=(ROOT/'crates/staged-math/src/tensor/intrinsic_codomain.rs').read_text()
    forwarding=re.search(r'intrinsic_real_metric!\((.*?)\);',intrinsic,re.S)
    expected_intrinsic={'EuclideanNorm','SquaredEuclideanNorm','FrobeniusNorm',
                        'SquaredFrobeniusNorm','MaximumAbsoluteMagnitude',
                        'AxisEuclideanNorms','AxisSquaredEuclideanNorms'}
    assert forwarding and set(re.findall(r'\b[A-Z]\w+',forwarding[1]))==expected_intrinsic
    print(json.dumps({'status':'pass','preserved_completion_cases':sum(actual.values()),'preserved_operation_families':len(actual),'approved_new_geometry_families':contract['approved_geometry_families'],'intrinsic_real_forwarding_families':sorted(expected_intrinsic),'scope':'static public grammar and typed completion routing; no numerical execution'},indent=2))
if __name__=='__main__':main()
