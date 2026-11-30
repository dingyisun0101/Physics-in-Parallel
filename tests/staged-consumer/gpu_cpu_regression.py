"""Compare new CPU execution with immutable qualified PiP timings; never rerun PiP.

Run after building the release staged-performance binary. All new process samples
and failures are retained separately from the frozen baseline archive.
"""
from pathlib import Path
import collections
import argparse
import hashlib
import json
import statistics
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'crates/staged-compute/docs/cpu-native-pool-2026-11-30'
OUTPUT = ROOT / 'target/gpu-qualification/cpu-regression'
BINARY = ROOT / 'target/staged-build/release/staged-performance'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--features', default='performance')
    arguments = parser.parse_args()
    output_root = arguments.output
    if output_root.exists() and any(output_root.rglob('*.json')):
        raise SystemExit('Measurement output already exists; choose a fresh --output directory.')
    qualification = json.loads((EVIDENCE / 'manifest.json').read_text())
    output_root.mkdir(parents=True, exist_ok=True)
    cases = []
    with tarfile.open(EVIDENCE / 'experiments.tar.gz') as archive:
        names = archive.getnames()
        for cohort in qualification['qualified']:
            groups = collections.defaultdict(list)
            for name in names:
                if name.startswith(cohort['name'] + '/') and name.endswith('-native.json'):
                    report = json.load(archive.extractfile(name))
                    options = report['options']
                    key = (options['operation'], options['precision'], options['length'])
                    groups[key].append(report)
            assert len(groups) == cohort['comparisons'], (cohort['name'], len(groups), cohort['comparisons'])
            for key, references in sorted(groups.items()):
                assert len(references) == 3
                cases.append((cohort, key, references))
    print(f'Reusing {len(cases)} frozen baseline comparisons.', flush=True)
    results = []
    for index, (cohort, key, references) in enumerate(cases):
        operation, precision, length = key
        destination = output_root / cohort['name']
        destination.mkdir(exist_ok=True)
        options = references[0]['options']
        medians = []
        for repeat in range(1, 4):
            stem = f'{repeat:02}-{operation}-{precision}-{length}'
            command = ['taskset', '-c', ','.join(map(str, cohort['affinity'])), str(BINARY), '--run', '--diagnostic', '--mode', 'automatic']
            for option, field in [('--operation', 'operation'), ('--precision', 'precision'), ('--length', 'length'), ('--batch', 'batch'), ('--samples', 'samples'), ('--warmup', 'warmup'), ('--warmup-ms', 'minimum_warmup_ms'), ('--units', 'units'), ('--lanes', 'lanes')]:
                command += [option, str(options[field])]
            with (destination / f'{stem}.json').open('w') as output, (destination / f'{stem}.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, stdout=output, stderr=log, check=True, timeout=60)
            report = json.loads((destination / f'{stem}.json').read_text())
            assert report['exact_checks'] == 2 and report['staged_payload_after_drop'] == 0
            medians.append(report['measurements'][0]['execution']['median_ns'])
        frozen = statistics.median(report['measurements'][0]['execution']['median_ns'] for report in references)
        candidate = statistics.median(medians)
        allowance = max(frozen * qualification['acceptance']['relative_allowance'], qualification['acceptance']['absolute_allowance_ns'])
        result = dict(cohort=cohort['name'], operation=operation, precision=precision, length=length, frozen_pip_ns=frozen, candidate_ns=candidate, ratio=candidate/frozen, added_ns=candidate-frozen, passed=candidate <= frozen+allowance)
        results.append(result)
        if not result['passed'] or (index+1) % 24 == 0:
            print(f'{index+1}/{len(cases)}: {cohort["name"]} {key}, ratio={result["ratio"]:.3f}, passed={result["passed"]}', flush=True)
    summary = dict(format='staged.gpu-cpu-regression.v1', build_features=arguments.features, baseline_reexecuted=False, binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(), comparisons=len(results), successful_processes=len(results)*3, exact_checks=len(results)*6, failures=sum(not result['passed'] for result in results), results=results)
    (output_root.parent / (output_root.name+'-analysis.json')).write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({key: value for key, value in summary.items() if key != 'results'}), flush=True)


if __name__ == '__main__':
    main()
