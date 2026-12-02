#!/usr/bin/env python3
"""Reclaim completed test-only metadata; preserve loaded code, discovery and all evidence."""
from pathlib import Path
import datetime
import json
import re
import shutil
from qualify_algebra import ROOT, strip_test_metadata, prune_test_incremental


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    evidence = ROOT / 'crates/staged-math/docs/qualification/cleanup' / stamp
    evidence.mkdir(parents=True)
    free_before = shutil.disk_usage(ROOT).free
    suites = {path.stem for path in (ROOT / 'tests/staged-math-consumer/tests').glob('*.rs')}
    files, incremental = [], []
    # Do not run alongside Cargo. Only test harnesses from the finite suite inventory qualify.
    for suite in sorted(suites):
        for binary in sorted((ROOT / 'target/staged-build/debug/deps').glob(suite + '-*')):
            if not re.fullmatch(re.escape(suite) + r'-[0-9a-f]+', binary.name):
                continue
            if binary.is_file():
                with binary.open('rb') as stream:
                    if stream.read(4) == b'\x7fELF':
                        files.append(strip_test_metadata(binary))
        incremental.extend(prune_test_incremental(suite))
    report = {'scope': 'completed test harness debug/symbol metadata and test-only incremental objects',
              'files': files, 'incremental_cleanup': incremental,
              'bytes_stripped': sum(item['bytes_before'] - item['bytes_after'] for item in files),
              'bytes_incremental_removed': sum(item['bytes_removed'] for item in incremental),
              'filesystem_free_change': shutil.disk_usage(ROOT).free - free_before,
              'preserved': 'all loaded sections, test discovery, source, frozen references, numerical outputs, logs, dependency archives and reports'}
    (evidence / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ['files', 'incremental_cleanup']}))
    print(evidence / 'report.json')


if __name__ == '__main__':
    main()
