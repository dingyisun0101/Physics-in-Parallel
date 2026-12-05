#!/usr/bin/env python3
"""Join immutable final gates and verify current runtime, samples, limits and consumers.

This tool never builds historical producers or regenerates reference payloads.
Only runtime sources and Rustdoc-included documents must match current files;
status documentation and audit tooling may be consolidated after qualification.
"""
from pathlib import Path
from collections import Counter
import argparse
import datetime
import gzip
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'crates/staged-math/docs/qualification'
BASELINE = 'b213aba570586bf50e3c7f7c05beb68aa67fcf062bbac33993f4af22c3fc5dc3'
FAMILIES = dict(native_operation_performance=157, broad_operation_performance=507,
                scientific_tool_performance=24, structured_performance=12,
                inner_product_performance=20, compact_reduction_performance=12,
                packed_performance=24, object_collection_performance=24,
                native_performance=192, tensor_layout_performance=60,
                general_operation_performance=90)


def digest(path):
    """Hash exact bytes, without timestamps or filesystem metadata."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_files():
    """Include both backend owners, manifests, lock and the approved CPU patch."""
    paths = [ROOT / 'Cargo.toml', ROOT / 'Cargo.lock']
    for folder in ['crates/staged-math', 'crates/staged-compute', 'vendor/cubecl-cpu']:
        paths.extend(path for path in (ROOT / folder).rglob('*') if path.is_file()
                     and 'qualification' not in path.parts
                     and ('src' in path.relative_to(ROOT / folder).parts
                          or path.name in ['Cargo.toml', 'Cargo.lock', 'build.rs'])
                     and path.suffix in ['.rs', '.toml', '.lock'])
    return sorted(set(paths))


def verify_limits(report):
    """Require completed kernel-enforced host limits and absence of OOM events."""
    limits = report['resource_limits']
    assert limits['exit_code'] == 0
    assert limits['resource_fraction'] <= 0.30
    quota, period = limits['verified']['cpu.max']
    assert quota / period <= 0.30 * limits['visible_cpu_count']
    assert limits['verified']['memory.max'] <= 0.30 * limits['physical_memory_bytes']
    events = dict(line.split() for line in limits['usage']['memory.events'].splitlines())
    assert int(events['oom']) == int(events['oom_kill']) == 0


def verify_partition(report):
    """Require an actually observed private GPU partition and successful teardown."""
    device = report['gpu_partition']
    assert device['partition_verified'] and device['executed'] and device['all_passed']
    assert device['exit_code'] == device['shutdown']['exit_code'] == 0
    assert 0 < device['observed_multiprocessor_fraction'] <= 0.30
    assert device['max_device_memory_bytes'] <= 0.30 * device['hardware']['memory_bytes']
    assert device['partitioned_probe']['multiprocessors'] <= 0.30 * device['unpartitioned_probe']['multiprocessors']


def verify_core_control(path, report):
    """Verify the fixed final measurement setup without filtering any timing samples."""
    assert report['physical_control_cpu'] == 4 and report['observer_cpu'] == 8
    assert report['observer_interval_seconds'] == 0.1
    assert digest(path.parent / 'measurement-controller.py') == report['measurement_controller_sha256']
    assert {4, 8}.issubset(report['resource_limits']['allowed_cpus'])
    observations = json.loads(gzip.decompress((path.parent / 'core-observations.json.gz').read_bytes()))
    assert len(observations) > 100
    times = [sample['monotonic'] for sample in observations]
    assert all(right > left for left, right in zip(times, times[1:]))
    assert times[-1] - times[0] >= 0.95 * sum(command['seconds'] for command in report['commands'])
    for sample in observations:
        assert set(sample['frequencies_khz']) == {'0', '4'}
        assert all(int(frequency) > 0 for frequency in sample['frequencies_khz'].values())
        assert len(sample['cpu_stat']) == 2
        assert [line.split()[0] for line in sample['cpu_stat']] == ['cpu0', 'cpu4']


def verify_archive(path, report, hashes, archive_name='sources.tar.gz'):
    """Match qualified runtime against both the report and its archived source bytes."""
    with tarfile.open(path.parent / archive_name, 'r:gz') as archive:
        for name, sha in hashes.items():
            if 'source_sha256' in report:
                assert report['source_sha256'].get(name) == sha, (path, name)
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == sha, (path, name)


def verify_performance(path, report, mode, round=3):
    """Recompute medians, fixed budgets and complete family identities from raw samples."""
    assert report['round']==round and report['mode']==mode
    assert report['all_families_completed'] and not report['partial_family_selection']
    assert not report['budget_misses']
    assert report['complete_call_budget'] == {'relative': 1.25, 'absolute_ns': 1000}
    assert report['native_scalar_budget'] == {'relative': 1.1, 'absolute_ns': 0.5}
    expected = dict(FAMILIES, **({'gpu_performance': 8} if mode == 'mixed' else {}))
    assert Counter(case['family'] for case in report['cases']) == expected
    identities = [(case['family'], json.dumps(case['identity'], sort_keys=True)) for case in report['cases']]
    assert len(identities) == len(set(identities))
    for case in report['cases']:
        assert case['passed']
        measurement = case.get('measurement')
        if measurement and isinstance(measurement['samples'], dict):
            samples = measurement['samples']
            assert all(len(values) == 9 and all(math.isfinite(x) and x > 0 for x in values) for values in samples.values())
            reference, staged = (statistics.median(samples[k]) for k in ['reference', 'staged'])
            assert reference == measurement['reference_ns'] and staged == measurement['staged_ns']
            budget = {'relative': 1.1, 'absolute_ns': 0.5} if case['family'] == 'native_operation_performance' else {'relative': 1.25, 'absolute_ns': 1000}
            assert measurement['budget'] == budget
            assert staged <= reference * budget['relative'] + budget['absolute_ns']
        elif measurement:
            if case['family'] == 'object_collection_performance':
                assert measurement['warmup_ns'] >= 20_000_000
            assert all(len(values) == 9 and all(math.isfinite(x) and x > 0 for x in values) for values in measurement['samples'])
            medians = [statistics.median(values) for values in measurement['samples']]
            if 'warm_ns' in measurement:
                assert medians == measurement['warm_ns']
                assert all(value <= 1.2 * medians[0] + 2000 for value in medians[1:])
                assert medians[2] <= 1.1 * medians[1] + 100
            if case['family'] == 'native_performance':
                assert measurement['warmup_ns'] >= 20_000_000
                assert measurement['calibration_min_ns'] >= 5_000_000
                assert measurement['repetitions'] > 0
                assert medians == [measurement[k] for k in ['pip_unchecked_ns_per_element', 'checked_kernel_ns_per_element', 'staged_ns_per_element']]
                assert medians[2] <= 1.1 * medians[1] + 0.5
            assert all(value for key, value in measurement.items() if key.endswith('_pass') and isinstance(value, bool))
        else:
            assert all(value['passed'] for value in case['comparisons'].values())
            for reference in case['comparisons']:
                actual = case['median_ns'][case['identity']['destination']]
                assert actual <= case['median_ns'][reference] * 1.25 + 1000
    # Raw profile samples corroborate every derived median retained by the runner.
    for family in expected:
        rows = [json.loads(line) for line in gzip.decompress((path.parent / (family + '.stdout.gz')).read_bytes()).decode().splitlines() if line.startswith('{')]
        direct = [row for row in rows if 'profiles' not in row]
        measured = [case['measurement'] for case in report['cases'] if case['family'] == family and 'measurement' in case]
        assert direct == measured
        for row in rows:
            for profile in row.get('profiles', []):
                samples = profile['samples']
                variants = {variant: statistics.median([sample['measurement']['ns_per_operation'] for sample in samples if sample['variant'] == variant]) for variant in {sample['variant'] for sample in samples}}
                matches = [case for case in report['cases'] if case['family'] == family and 'median_ns' in case and all(case['identity'].get(key) == profile[key] for key in ['representation', 'entries', 'operation', 'source_fixture'] if key in profile)]
                assert matches and all(case['median_ns'] == variants for case in matches)
    if mode == 'mixed':
        verify_partition(report)
        gpu = [case['measurement'] for case in report['cases'] if case['family'] == 'gpu_performance']
        assert sum(case['target'] == 'Gpu' for case in gpu) == 2
        for case in gpu:
            on_gpu = case['length'] == 8388608
            payload = case['length'] * {'f32': 4, 'f64': 8}[case['representation']]
            assert case['target'] == ('Gpu' if on_gpu else 'Cpu') and case['device'].startswith('cuda:')
            assert case['gpu_resident_bytes'] == (payload if on_gpu else 0)
            assert case['cpu_resident_bytes'] == (0 if on_gpu else payload)


def verify_consumers(downstream_path, report):
    """Recreate only probe instrumentation to compare archived candidate sources with live apps."""
    assert report['policy']['old_source_built'] is False
    assert report['policy']['baseline_manifest_sha256'] == BASELINE
    assert sum(len(app['checks']) for app in report['applications'].values()) == 36
    assert all(app['all_exact'] and all(check['exact'] for check in app['checks']) for app in report['applications'].values())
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
                with (instrumented / 'Cargo.toml').open('a') as manifest:
                    manifest.write('\n[workspace]\n')
            template = (ROOT / 'tests/migration' / ('downstream-' + app + '.rs')).read_text()
            audit.inject(instrumented, app, probe_path, template, 'new')
            with tarfile.open(downstream_path.parent / (app + '-sources.tar.gz'), 'r:gz') as archive:
                for item in archive:
                    if item.isfile() and item.name != 'Cargo.lock' and (item.name.endswith('.rs') or Path(item.name).name == 'Cargo.toml'):
                        expected = instrumented / item.name
                        if not expected.exists():
                            expected = live / item.name
                        assert expected.exists() and expected.read_bytes() == archive.extractfile(item).read(), (app, item.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True, help='JSON map of thirteen completed final gate paths, relative to repository root')
    args = parser.parse_args()
    paths = {name: ROOT / path for name, path in json.loads(args.reports.read_text()).items()}
    canonical={'performance_cpu', 'performance_mixed', 'cpu_correctness', 'public_docs', 'gpu', 'downstream', 'workflow'}
    rounds={f'performance_{mode}_round_{round}' for mode in ['cpu','mixed'] for round in [1,2,3]}
    assert set(paths)==canonical|rounds
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in runtime_files()}
    included = {}
    for source in runtime_files():
        if source.suffix == '.rs':
            for relative in re.findall(r'include_(?:str|bytes)!\("([^"]+)"\)', source.read_text()):
                path = (source.parent / relative).resolve()
                included[str(path.relative_to(ROOT))] = digest(path)
    for name, report in reports.items():
        assert report['all_passed'], name
        verify_limits(report)
        if name == 'downstream':
            verify_archive(paths[name], report, hashes, 'pip-sources.tar.gz')
        else:
            assert report['source_unchanged_during_run'], name
            verify_archive(paths[name], report, hashes)
            captured_includes = {path: sha for path, sha in included.items() if path in report['source_sha256']}
            verify_archive(paths[name], report, captured_includes)
            if name in ['performance_cpu', 'performance_mixed', 'gpu']:
                assert len(captured_includes) == len(included)
        if name.startswith('performance_'):
            verify_core_control(paths[name], report)
            mode=name.split('_')[1]
            verify_performance(paths[name],report,mode,int(name.rsplit('_',1)[1]) if '_round_' in name else 3)
    verify_partition(reports['gpu'])
    samples=reports['gpu']['measurements'];assert len(samples)==180
    profile_keys=set()
    observed=set()
    for sample in samples:
        profile=(sample['operation'],sample['representation'],sample['entries'])
        profile_keys.add(profile);identity=(*profile,sample['round'],sample['includes_observation']);assert identity not in observed;observed.add(identity)
        assert sample['forced_provider'] and sample['gpu_launches']>0
        assert sample['round'] in [1,2,3]
        for key in ['cpu_samples_ns','gpu_samples_ns']:
            assert len(sample[key])==9 and all(math.isfinite(value) and value>0 for value in sample[key])
    assert len(profile_keys)==30 and len(observed)==len(profile_keys)*3*2
    for mode in ['cpu','mixed']:
        for round in [1,2,3]:
            assert reports[f'performance_{mode}_round_{round}']['all_passed']
    # A provider comparison does not claim that automatic placement chose GPU,
    # and upload/observation costs remain explicit in the raw measurements.

    commands = {command['name']: command for command in reports['gpu']['commands']}
    assert all(commands[name]['passed'] > 0 and commands[name]['failed'] == commands[name]['ignored'] == 0 for name in ['compute-device', 'compute-consumer', 'math-device', 'math-public-mixed'])
    assert reports['cpu_correctness']['consumer_suite_selection']['all_available']
    assert len(reports['cpu_correctness']['consumer_suite_selection']['tests']) == 70
    assert all(command['exit_code'] == 0 for name in ['cpu_correctness', 'public_docs', 'gpu'] for command in reports[name]['commands'])
    verify_consumers(paths['downstream'], reports['downstream'])
    ergonomic_paths = [EVIDENCE / path for path in ['ergonomics/round-1/20261204T034906848125Z/report.json', 'ergonomics/round-2/20261204T035258096601Z/report.json', 'ergonomics/round-3/20261204T040204874297Z/combined-report.json']]
    ergonomic = [json.loads(path.read_text()) for path in ergonomic_paths]
    assert all(report['all_passed'] for report in ergonomic)
    for repository, application in ergonomic[-1]['applications'].items():
        assert application['source_unchanged_during_run']
        for relative, sha in application['source_sha256'].items():
            assert digest(ROOT.parent / repository / relative) == sha, (repository, relative)
    verification = subprocess.run(['python3', 'tests/migration/frozen.py', '--verify-only'], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    assert digest(ROOT / 'tests/migration/baselines/manifest.json') == BASELINE
    api = json.loads((ROOT / 'tests/staged-math-consumer/public_api_catalog.json').read_text())
    counts = {'cpu_tests': sum(command.get('passed', 0) for command in reports['cpu_correctness']['commands']), 'gpu_suite_tests': sum(command.get('passed', 0) for command in reports['gpu']['commands']), 'downstream_exact': 36, 'performance_cpu': len(reports['performance_cpu']['cases']), 'performance_mixed': len(reports['performance_mixed']['cases']), 'exports': len(api['items']), 'own_signatures': sum(len(signatures) for item in api['items'].values() for signatures in item['methods'].values()), 'ergonomics_round_three': ergonomic[-1]['passed']}
    assert counts == {'cpu_tests': 426, 'gpu_suite_tests': 73, 'downstream_exact': 36, 'performance_cpu': 1122, 'performance_mixed': 1130, 'exports': 223, 'own_signatures': 4620, 'ergonomics_round_three': 173}, counts
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = EVIDENCE / 'readiness' / stamp
    directory.mkdir(parents=True)
    report = {'format': 'staged.final-campaign.v1', 'all_passed': True, 'runtime_sha256': hashes, 'included_document_sha256': included, 'counts': counts, 'gates': {name: {'report': str(path.relative_to(ROOT)), 'sha256': digest(path)} for name, path in paths.items()}, 'ergonomics': [{'report': str(path.relative_to(ROOT)), 'sha256': digest(path)} for path in ergonomic_paths], 'baseline_manifest_sha256': BASELINE, 'frozen_verification': verification.stdout, 'scope': 'CUDA expansion: full CPU and actual-device correctness/integration, 36 frozen comparisons, three complete CPU and mixed performance rounds, plus three forced-provider rounds for 30 representation/operation profiles', 'provider_measurement_records':180,'provider_profiles':30,'performance_measurement_core':4,'read_only_observer_core':8,'limits': 'Finite declared corpus, not universal parity. CUDA supports the algorithm/storage/representation combinations listed in GPU.md. Unsupported combinations retain the native CPU implementation. Forced provider timings do not claim automatic placement or universal GPU speedup. Native sparse factorization, physics migration, publication and main merge excluded.'}
    (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    shutil.copyfile(__file__, directory / 'runner.py')
    shutil.copyfile(args.reports, directory / 'reports.json')
    (directory.parent / 'latest.json').write_text(json.dumps({'report': stamp + '/report.json', 'all_passed': True}, indent=2) + '\n')
    print(directory / 'report.json')


if __name__ == '__main__':
    main()
