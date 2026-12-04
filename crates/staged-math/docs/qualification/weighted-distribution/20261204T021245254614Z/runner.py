"""Qualify native sampling and contextual observation documentation; no GPU execution or benchmarks."""
from pathlib import Path
import datetime, gzip, hashlib, json, os, shutil, subprocess, time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence=root/'crates/staged-math/docs/qualification/weighted-distribution'/stamp
evidence.mkdir(parents=True)
shutil.copyfile(__file__,evidence/'runner.py')
paths=sorted(p for p in (root/'crates/staged-math/src').rglob('*.rs'))
paths += [root/'crates/staged-math/docs/TUTORIAL.md',root/'crates/staged-math/Cargo.toml',root/'Cargo.lock']
def digest(p):
    with p.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
hashes={str(p.relative_to(root)):digest(p) for p in paths}
features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
cargo=['cargo','+1.97.0']
commands=[
 ('fmt',cargo+['fmt','--all','--','--check']),
 ('math-docs',cargo+['test','--offline','-p','staged-math','--features',features,'--doc','--','--test-threads=1']),
 ('cuda-compile-only',cargo+['clippy','--offline','-p','staged-math','--features',features+',cuda','--all-targets','--','-D','warnings']),
 ('algorithms-serde-no-cpu',cargo+['clippy','--offline','-p','staged-math','--no-default-features','--features','algorithms,serde','--','-D','warnings']),
 ('structures-serde-no-cpu',cargo+['clippy','--offline','-p','staged-math','--no-default-features','--features','structures,serde','--','-D','warnings']),
 ('public-docs',['env','RUSTDOCFLAGS=-D warnings']+cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps']),
 ('api-generate',['python3','tests/staged-math-consumer/audit_public_api.py','--write']),
 ('api-check',['python3','tests/staged-math-consumer/audit_public_api.py']),
 ('diff-check',['git','diff','--check']),
]
print('Evidence:',evidence.relative_to(root),flush=True)
results=[]
import re
for name,command in commands:
    started=time.monotonic()
    result=subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (evidence/(name+'.log.gz')).write_bytes(gzip.compress(result.stdout.encode(),mtime=0))
    counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored',result.stdout)
    results.append({'name':name,'command':command,'exit_code':result.returncode,'seconds':time.monotonic()-started,
                    'passed':sum(int(c[0]) for c in counts),'failed':sum(int(c[1]) for c in counts)})
    report={'format':'staged-math.weighted-distribution-docs.v1','scope':'Snapshot-owned mathematical weighted distribution documentation and feature qualification; no GPU kernel or performance round',
            'commands':results,'all_passed':len(results)==len(commands) and all(c['exit_code']==0 for c in results),
            'runtime_and_tutorial_sha256':hashes,'runtime_and_tutorial_unchanged':all(digest(root/p)==h for p,h in hashes.items()),
            'resource_limits':json.loads(Path('/tmp/staged-distribution-docs-limits.json').read_text())}
    (evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(name, 'PASS' if result.returncode==0 else 'FAIL',results[-1]['passed'],'tests',flush=True)
    if result.returncode:
        print(result.stdout[-16000:],flush=True)
        raise SystemExit(result.returncode)
print('Generated inventory:',(evidence/'api-check.log.gz').relative_to(root),flush=True)
