"""Check the CUDA consumer with optional sparse/algorithm features disabled."""
from pathlib import Path
import json
import os
import subprocess
import time

root = Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
output = Path('/tmp/staged-recipe-cuda-static')
output.mkdir(exist_ok=True)
environment = os.environ.copy()
environment.update(CARGO_HOME=str(root / 'target/staged-cargo-home'),
                   CARGO_TARGET_DIR=str(root / 'target/staged-build'))
command = ['cargo', '+1.97.0', 'clippy', '--offline', '-p', 'staged-math-consumer',
           '--no-default-features', '--features', 'cuda', '--test', 'gpu', '--', '-D', 'warnings']
started = time.monotonic()
result = subprocess.run(command, cwd=root, env=environment, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(output / 'cuda-minimal.log').write_text(result.stdout)
(output / 'report.json').write_text(json.dumps(dict(command=command,
    exit_code=result.returncode, seconds=time.monotonic() - started), indent=2) + '\n')
print(result.stdout[-14000:], flush=True)
raise SystemExit(result.returncode)
