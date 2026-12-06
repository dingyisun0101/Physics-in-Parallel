"""Compile all API consumers without running a performance or device campaign."""
from pathlib import Path
import json
import os
import subprocess
import time

root = Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
output = Path('/tmp/staged-recipe-final-static')
output.mkdir(exist_ok=True)
environment = os.environ.copy()
environment.update(CARGO_HOME=str(root / 'target/staged-cargo-home'),
                   CARGO_TARGET_DIR=str(root / 'target/staged-build'))
commands = [
    ('format', ['cargo', '+1.97.0', 'fmt', '-p', 'staged-math', '-p', 'staged-math-consumer', '--check']),
    ('all-consumer-features-clippy', ['cargo', '+1.97.0', 'clippy', '--offline', '-p', 'staged-math-consumer', '--all-features', '--all-targets', '--', '-D', 'warnings']),
]
results = []
for name, command in commands:
    started = time.monotonic()
    result = subprocess.run(command, cwd=root, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output / (name + '.log')).write_text(result.stdout)
    results.append(dict(name=name, command=command, exit_code=result.returncode,
                        seconds=time.monotonic() - started))
    (output / 'report.json').write_text(json.dumps(dict(commands=results,
        all_passed=len(results) == len(commands) and all(item['exit_code'] == 0 for item in results)), indent=2) + '\n')
    print(name + ': ' + ('PASS' if result.returncode == 0 else 'FAIL'), flush=True)
    if result.returncode:
        print(result.stdout[-14000:], flush=True)
        raise SystemExit(result.returncode)
