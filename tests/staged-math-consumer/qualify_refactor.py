#!/usr/bin/env python3
"""Serial CPU refactor gate; use limited_run.py for the approved resource ceiling.

Keeps frozen baseline data unchanged and removes completed debug executables.
The enclosing limiter finalizes resource accounting after this process exits;
copy its completed record into the emitted report before recording the checkpoint.
"""
from pathlib import Path
import datetime
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tarfile
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--resource-record', type=Path, default=Path('/tmp/staged-foundation-qualification-limits.json'))
parser.add_argument('--scope', default='Phase 1 intermediate CPU correctness checkpoint; no phase, ergonomic round or performance round declared complete', help='Describe the actual revision and qualification scope in its report.')
parser.add_argument('--test', dest='tests', action='append', help='Select one affected external consumer suite; repeat as needed. Default: every suite.')
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
available_tests = {path.stem: path for path in (root/'tests/staged-math-consumer/tests').glob('*.rs')}
selected_tests = sorted(available_tests if args.tests is None else set(args.tests))
unknown_tests = sorted(set(selected_tests)-available_tests.keys())
if unknown_tests:
    parser.error('unknown consumer suites: '+', '.join(unknown_tests))
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence = root / 'crates/staged-math/docs/qualification/refactor-foundation' / stamp
evidence.mkdir(parents=True)
shutil.copyfile(__file__, evidence / 'runner.py')
print(f'Evidence: {evidence.relative_to(root)}', flush=True)
environment = os.environ.copy()
environment.update(CARGO_HOME=str(root / 'target/staged-cargo-home'), CARGO_TARGET_DIR=str(root / 'target/staged-build'))
spec = importlib.util.spec_from_file_location('qualification', root / 'tests/staged-math-consumer/qualify_algebra.py')
qualification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)
paths = [root / 'Cargo.toml', root / 'Cargo.lock']
for directory in ['crates/staged-math', 'crates/staged-compute', 'vendor/cubecl-cpu', 'tests/staged-math-consumer', 'tests/staged-consumer']:
    paths.extend(path for path in (root / directory).rglob('*') if path.is_file() and 'qualification' not in path.parts and '__pycache__' not in path.parts)
paths = sorted(set(paths))
def digest(path):
    """Hash large artifacts without a second file-sized allocation."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
hashes = {str(path.relative_to(root)): digest(path) for path in paths}
with tarfile.open(evidence / 'sources.tar.gz', 'w:gz') as archive:
    for path in paths:
        archive.add(path, arcname=str(path.relative_to(root)))
baseline = digest(root / 'tests/migration/baselines/manifest.json')
features = 'cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms,performance'
cargo = ['cargo', '+1.97.0']
commands = [
    ('consumer-clippy', cargo + ['clippy', '--offline', '-p', 'staged-math-consumer', '--features', features, '--all-targets', '--', '-D', 'warnings'], None),
    ('boundaries', ['python3', 'tests/staged-math-consumer/check_boundaries.py'], None),
    ('effect-inventory', ['python3', 'tests/staged-math-consumer/audit_effects.py'], None),
    ('operation-completion-cases', ['python3', 'tests/staged-math-consumer/audit_operation_completion.py'], None),
    ('public-api-inventory', ['python3', 'tests/staged-math-consumer/audit_public_api.py'], None),
    ('frozen-before', ['python3', 'tests/migration/frozen.py', '--verify-only'], None),
]
for feature in ['', 'deferred', 'tensor', 'algorithms', 'sparse', 'structures', 'formulations', 'transforms', 'random-streams', 'serde']:
    command = cargo + ['clippy', '--offline', '-p', 'staged-math', '--no-default-features']
    if feature:
        command += ['--features', feature]
    commands.append(('independent-' + (feature or 'scalar'), command + ['--', '-D', 'warnings'], None))
commands.append(('library', cargo + ['test', '--offline', '-p', 'staged-math', '--features', features.replace(',performance', ''), '--lib'], 'staged_math'))
for path in [available_tests[name] for name in selected_tests]:
    commands.append((path.stem, cargo + ['test', '--offline', '-p', 'staged-math-consumer', '--features', features, '--test', path.stem], path.stem))
commands.append(('frozen-after', ['python3', 'tests/migration/frozen.py', '--verify-only'], None))
results, cleanup, incremental_cleanup = [], [], []
for name, command, suite in commands:
    started = time.monotonic()
    result = subprocess.run(command, cwd=root, env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (evidence / (name + '.log.gz')).write_bytes(gzip.compress(result.stdout.encode(), mtime=0))
    counts = re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored', result.stdout)
    entry = {'name': name, 'command': command, 'exit_code': result.returncode, 'seconds': time.monotonic() - started,
             'passed': sum(int(count[0]) for count in counts), 'failed': sum(int(count[1]) for count in counts), 'ignored': sum(int(count[2]) for count in counts)}
    results.append(entry)
    print(f"{name}: {'PASS' if result.returncode == 0 else 'FAIL'} ({entry['passed']} tests)", flush=True)
    report = {'format': 'staged-math.refactor-foundation.v1', 'scope': args.scope,
              'consumer_suite_selection': {'tests': selected_tests, 'all_available': set(selected_tests) == available_tests.keys()},
              'commands': results, 'all_passed': len(results) == len(commands) and all(item['exit_code'] == 0 for item in results),
              'source_sha256': hashes, 'source_unchanged_during_run': all(digest(root / path) == value for path, value in hashes.items()),
              'baseline_manifest_before': baseline, 'baseline_manifest_after': digest(root / 'tests/migration/baselines/manifest.json'),
              'resource_limits': json.loads(args.resource_record.read_text())}
    (evidence / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    if result.returncode:
        print(result.stdout, flush=True)
        break
    if suite:
        artifacts = subprocess.check_output(command + ['--no-run', '--message-format=json'], cwd=root, env=environment, text=True, stderr=subprocess.DEVNULL)
        for line in artifacts.splitlines():
            artifact = json.loads(line)
            if artifact.get('reason') == 'compiler-artifact' and artifact.get('executable') and artifact.get('profile', {}).get('test'):
                executable = Path(artifact['executable']).resolve()
                assert executable.parent == (root/'target/staged-build/debug/deps').resolve()
                cleanup.append({'path': str(executable.relative_to(root)), 'bytes_removed': executable.stat().st_size, 'sha256': digest(executable), 'reason': 'completed debug test executable; numerical results and sources retained'})
                executable.unlink()
        incremental_cleanup.extend(qualification.prune_test_incremental(suite))
        if suite != 'staged_math':
            incremental_cleanup.extend(qualification.prune_test_incremental('staged_math'))
report['all_passed'] = report['all_passed'] and report['source_unchanged_during_run']
(evidence / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
(evidence / 'cleanup.json').write_text(json.dumps({'executables': cleanup, 'incremental': incremental_cleanup}, indent=2) + '\n')
raise SystemExit(0 if report['all_passed'] else 1)
