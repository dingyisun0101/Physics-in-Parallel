#!/usr/bin/env python3
"""Join current-source qualification gates; never build or regenerate expected results."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import tarfile
import tempfile
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_files():
    paths = [ROOT / 'Cargo.toml', ROOT / 'Cargo.lock']
    for folder in ['crates/staged-math', 'crates/staged-compute', 'vendor/cubecl-cpu']:
        paths.extend(path for path in (ROOT / folder).rglob('*') if path.is_file()
                     and ('src' in path.relative_to(ROOT / folder).parts
                          or path.name in ['Cargo.toml', 'Cargo.lock', 'build.rs'])
                     and path.suffix in ['.rs', '.toml', '.lock'])
    return sorted(set(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algebra', type=Path, required=True)
    parser.add_argument('--performance', type=Path, required=True)
    parser.add_argument('--downstream', type=Path, required=True)
    parser.add_argument('--downstream-suites', type=Path, required=True)
    args = parser.parse_args()
    reports = {name: json.loads(path.read_text()) for name, path in vars(args).items()}
    assert all(report['all_passed'] for report in reports.values()), 'A required gate failed'
    assert reports['algebra']['source_unchanged_during_run']
    assert reports['performance']['source_unchanged_during_run']
    for repository, application in reports['downstream_suites']['applications'].items():
        assert application['source_unchanged_during_run'], repository
        for relative, sha in application['source_sha256'].items():
            assert digest(ROOT.parent / repository / relative) == sha, (repository, relative)
    paths = runtime_files()
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    for name in ['algebra', 'performance']:
        captured = reports[name]['source_sha256']
        assert all(captured.get(path) == sha for path, sha in hashes.items()), (name, 'runtime source differs')
    # Frozen candidates used a disposable immutable snapshot, not the live checkout.
    source_archive = args.downstream.parent / 'pip-sources.tar.gz'
    with tarfile.open(source_archive, 'r:gz') as archive:
        for path, sha in hashes.items():
            assert hashlib.sha256(archive.extractfile(path).read()).hexdigest() == sha, ('downstream', path)
    sys.path.insert(0, str(ROOT / 'tests/migration'))
    import downstream as audit
    with tempfile.TemporaryDirectory(prefix='staged-readiness-source-') as temporary:
        for app, (repository, _, probe_path) in audit.REPOS.items():
            live = ROOT.parent / repository
            instrumented = Path(temporary) / repository
            for relative in [probe_path, 'Cargo.toml'] + (['core/Cargo.toml'] if app == 'fandong' else []):
                target = instrumented / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(live / relative, target)
            if app != 'fandong':
                with (instrumented / 'Cargo.toml').open('a') as manifest_file:
                    manifest_file.write('\n[workspace]\n')
            template = (ROOT / 'tests/migration' / ('downstream-' + app + '.rs')).read_text()
            audit.inject(instrumented, app, probe_path, template, 'new')
            with tarfile.open(args.downstream.parent / (app + '-sources.tar.gz'), 'r:gz') as archive:
                for item in archive:
                    if not item.isfile() or item.name == 'Cargo.lock':
                        continue
                    if item.name.endswith('.rs') or Path(item.name).name == 'Cargo.toml':
                        expected = instrumented / item.name
                        if not expected.exists():
                            expected = live / item.name
                        assert expected.exists() and expected.read_bytes() == archive.extractfile(item).read(), (app, item.name)
    verification = subprocess.run(['python3', 'tests/migration/frozen.py', '--verify-only'], cwd=ROOT,
                                  text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    manifest = ROOT / 'tests/migration/baselines/manifest.json'
    assert reports['algebra']['baseline_manifest_before'] == digest(manifest) == reports['algebra']['baseline_manifest_after']
    assert reports['performance']['baseline_before'] == digest(manifest) == reports['performance']['baseline_after']
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = ROOT / 'crates/staged-math/docs/qualification/readiness' / stamp
    directory.mkdir(parents=True)
    report = {'all_passed': True, 'runtime_sha256': hashes,
              'gates': {name: {'report': str(path.resolve().relative_to(ROOT)),
                               'sha256': digest(path), 'all_passed': True}
                        for name, path in vars(args).items()},
              'baseline_manifest_sha256': digest(manifest),
              'frozen_verification': verification.stdout,
              'scope': 'declared finite mathematical CPU API, independent features/layers, public docs, Workflow, matched scientific primitive performance, full downstream regressions and three exact frozen candidates',
              'limits': 'not universal mathematical/performance coverage, no sparse factor provider/full complex FFT/periodic minimum-image cells; no GPU device work under current resource ceiling; no physics migration, publication or main merge'}
    (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (directory.parent / 'latest.json').write_text(json.dumps({'report': stamp + '/report.json', 'scope': report['scope']}, indent=2) + '\n')
    print(directory / 'report.json')


if __name__ == '__main__':
    main()
