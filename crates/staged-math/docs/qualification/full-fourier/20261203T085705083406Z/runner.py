from pathlib import Path
import datetime,gzip,hashlib,json,os,shutil,subprocess,time,re
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence=root/'crates/staged-math/docs/qualification/full-fourier'/stamp;evidence.mkdir(parents=True)
shutil.copyfile(__file__,evidence/'runner.py');shutil.copyfile('/tmp/staged-fourier-module-split.json',evidence/'module-split.json')
paths=sorted(p for d in ['crates/staged-math/src','tests/staged-math-consumer/tests'] for p in (root/d).rglob('*.rs'))
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms,performance'
cargo=['cargo','+1.97.0']
commands=[('consumer-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--features',features,'--all-targets','--','-D','warnings']),('fourier-tests',cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test','complex_fourier','--test','fourier','--test','inferred_handles']),('all-features-clippy',cargo+['clippy','--offline','-p','staged-math','--all-features','--all-targets','--','-D','warnings']),('public-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps']),('boundaries',['python3','tests/staged-math-consumer/check_boundaries.py']),('frozen',['python3','tests/migration/frozen.py','--verify-only'])]
print('Evidence:',evidence.relative_to(root),flush=True);results=[]
for name,command in commands:
 env=os.environ.copy()
 if name=='public-docs':env['RUSTDOCFLAGS']='-Dwarnings'
 start=time.monotonic();r=subprocess.run(command,cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (evidence/(name+'.log.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0))
 counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored',r.stdout)
 entry=dict(name=name,command=command,exit_code=r.returncode,seconds=time.monotonic()-start,passed=sum(int(c[0]) for c in counts));results.append(entry)
 report=dict(format='staged-math.full-fourier.v1',scope='Final CPU Fourier checkpoint after private module extraction; no phase or performance round is complete',commands=results,source_sha256=hashes,source_unchanged_during_run=all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in hashes.items()),all_passed=len(results)==len(commands) and all(c['exit_code']==0 for c in results))
 (evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(name, 'PASS' if not r.returncode else 'FAIL',entry['passed'],'tests',flush=True)
 if r.returncode:print(r.stdout[-12000:],flush=True);raise SystemExit(r.returncode)
