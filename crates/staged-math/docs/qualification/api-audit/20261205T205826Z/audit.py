"""Reproduce source/catalog evidence for the second ergonomic audit; no numerical execution."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
CATALOG = ROOT / 'tests/staged-math-consumer/public_api_catalog.json'
catalog = json.loads(CATALOG.read_text())
spec = importlib.util.spec_from_file_location('surface_review', ROOT / 'tests/staged-math-consumer/review_api_reduction.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
metrics = review.metrics(catalog)

def family(page):
    """Account for every export by its actual public module; this is not a semantic proof."""
    parts = page.split('/')
    return '/'.join(parts[:2]) if parts[0] == 'algorithm' and len(parts) > 2 else parts[0] if len(parts) > 1 else 'root'

coverage = {page: {'family': family(page),
                    'declaration': item['declaration'],
                    'method_names': sorted(k[7:] for k in item['methods'] if k.startswith('method.'))}
            for page, item in catalog['items'].items()}
(OUT / 'coverage.json').write_text(json.dumps(coverage, indent=2) + '\n')

spec = importlib.util.spec_from_file_location('public_api', ROOT / 'tests/staged-math-consumer/audit_public_api.py')
public_api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public_api)
compute_docs = ROOT / 'target/staged-build/doc/staged_compute'
links = public_api.ExportLinks()
links.feed((compute_docs / 'all.html').read_text())
compute_coverage = {}
for page in sorted(links.links):
    parser = public_api.Members()
    parser.feed((compute_docs / page).read_text())
    compute_coverage[page] = {
        'declaration': ' '.join(''.join(parser.declaration).split()),
        'method_names': sorted(k[7:] for k in parser.members if k.startswith('method.')),
    }
assert len(compute_coverage) == 52
(OUT / 'compute-coverage.json').write_text(json.dumps(compute_coverage, indent=2) + '\n')

def command(arguments, name, expected=0):
    """Retain exact command/status/output, including deliberately failing inference probes."""
    result = subprocess.run(arguments, cwd=ROOT, capture_output=True, text=True)
    (OUT / (name + '.log')).write_text(result.stdout + result.stderr)
    assert result.returncode == expected, (name, result.returncode)
    return {'command': arguments, 'exit_code': result.returncode, 'expected_exit_code': expected, 'log': name + '.log'}

checks = [command(['python3', 'tests/staged-math-consumer/audit_public_api.py'], 'catalog'),
          command(['python3', 'tests/staged-math-consumer/review_api_reduction.py', '--output', str(OUT / 'surface-counts.json')], 'counts'),
          command(['python3', 'tests/staged-math-consumer/check_boundaries.py'], 'layer-boundaries')]

probes = {
    'generic_optional': ('''trait Recipe {}\nimpl Recipe for u8 {}\nimpl Recipe for u16 {}\nfn materialize(_: Option<impl Recipe>) {}\nfn main() { materialize(None); }\n''', 1, 'E0283'),
    'canonical_role': ('''struct Scalar;\nfn materialize(_: Option<Scalar>) {}\nfn main() { materialize(None); materialize(Some(Scalar)); }\n''', 0, None),
    'canonical_conversion': ('''struct Scalar;\nstruct Source;\nimpl From<Scalar> for Source { fn from(_: Scalar) -> Self { Self } }\nfn materialize(_: Option<Source>) {}\nfn main() { materialize(Some(Scalar)); }\n''', 1, 'E0308'),
}
for name, (source, expected, diagnostic) in probes.items():
    path = OUT / (name + '.rs')
    path.write_text(source)
    check = command(['rustc', '+1.97.0', '--edition=2024', '--emit=metadata', '-o', str(OUT / (name + '.rmeta')), str(path)], name, expected)
    if diagnostic:
        assert diagnostic in (OUT / check['log']).read_text()
    (OUT / (name + '.rmeta')).unlink(missing_ok=True)
    checks.append(check)

runtime = hashlib.sha256()
for directory in ('crates/staged-compute/src', 'crates/staged-math/src'):
    for path in sorted((ROOT / directory).rglob('*.rs')):
        runtime.update(str(path.relative_to(ROOT)).encode() + b'\0' + path.read_bytes())
summary = {
    'reviewed_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    'catalog_sha256': hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
    'runtime_sources_sha256': runtime.hexdigest(),
    'scope': 'Public API shape and representative usage; no new numerical, integration, GPU or performance qualification',
    'math_exports': len(coverage), 'math_export_families': dict(sorted(collections.Counter(family(p) for p in coverage).items())),
    'result_writer_operation_names': metrics['mathematical_operations'],
    'compute_exports': json.loads((OUT / 'surface-counts.json').read_text())['compute_root_exports'],
    'compute_coverage': 'compute-coverage.json',
    'resource_limits': 'resource-limits.json',
    'reproduction_script': 'audit.py',
    'checks': checks,
    'downstream_revisions': {name: subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT.parent / name, text=True).strip()
                             for name in ('DSES-simulator', 'OmniFluid', 'fandong', 'Scientific-Workflow')},
    'cleanup': 'Rust metadata probe outputs removed; dependency caches and frozen baselines untouched',
}
(OUT / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({'math_exports': len(coverage), 'math_operation_names': len(metrics['mathematical_operations']),
                  'compute_root_exports': len(summary['compute_exports']), 'checks': len(checks)}))
