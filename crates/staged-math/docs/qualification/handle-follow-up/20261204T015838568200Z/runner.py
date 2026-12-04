"""Qualify doc/error-bridge and Workflow follow-ups to the CPU handle checkpoint."""
from pathlib import Path
import datetime, gzip, hashlib, json, os, subprocess, time

root = Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence = root/'crates/staged-math/docs/qualification/handle-follow-up'/stamp
evidence.mkdir(parents=True)
paths = sorted(p for directory in ['crates/staged-math','tests/staged-consumer'] for p in (root/directory).rglob('*')
               if p.is_file() and 'qualification' not in p.parts and '__pycache__' not in p.parts)
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
features = 'cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
cargo = ['cargo', '+1.97.0']
commands = []
for name, selected in [('native',''), ('scalar','cpu'), ('math',features)]:
    command = cargo+['test','--offline','-p','staged-math','--no-default-features']
    if selected: command += ['--features',selected]
    commands.append((name+'-docs',command+['--doc','--','--test-threads=1']))
commands += [
 ('scalar-model',cargo+['test','--offline','-p','staged-math-consumer','--no-default-features','--features','scalar-cpu','--test','batch_initialization']),
 ('cuda-compile-only',cargo+['clippy','--offline','-p','staged-math','--features',features+',cuda','--all-targets','--','-D','warnings']),
 ('independent-default',cargo+['clippy','--offline','-p','staged-math','--no-default-features','--','-D','warnings']),
 ('independent-deferred',cargo+['clippy','--offline','-p','staged-math','--no-default-features','--features','deferred','--','-D','warnings']),
 ('full-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--features',features+',performance','--all-targets','--','-D','warnings']),
 ('workflow-clippy',cargo+['clippy','--offline','-p','staged-consumer','--features','math-workflow','--all-targets','--','-D','warnings']),
 ('workflow',cargo+['test','--offline','-p','staged-consumer','--features','math-workflow','--test','workflow','mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror','--','--exact']),
 ('frozen',['python3','tests/migration/frozen.py','--verify-only']),
 ('boundaries',['python3','tests/staged-math-consumer/check_boundaries.py']),
]
results = []
print('Evidence:',evidence.relative_to(root),flush=True)
for name,command in commands:
    started=time.monotonic()
    result=subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (evidence/(name+'.log.gz')).write_bytes(gzip.compress(result.stdout.encode(),mtime=0))
    entry={'name':name,'command':command,'exit_code':result.returncode,'seconds':time.monotonic()-started}
    import re
    counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored',result.stdout)
    entry.update(passed=sum(int(x[0]) for x in counts),failed=sum(int(x[1]) for x in counts),ignored=sum(int(x[2]) for x in counts))
    results.append(entry)
    report={'format':'staged-math.handle-follow-up.v1','commands':results,'source_sha256':hashes,
            'source_unchanged_during_run':all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in hashes.items()),
            'all_passed':len(results)==len(commands) and all(x['exit_code']==0 for x in results),
            'resource_limits':json.loads(Path('/tmp/staged-handle-followup-limits.json').read_text())}
    (evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(name, 'PASS' if not result.returncode else 'FAIL',entry['passed'],'tests',flush=True)
    if result.returncode:
        print(result.stdout[-18000:],flush=True)
        raise SystemExit(result.returncode)
