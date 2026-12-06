from pathlib import Path
import json,gzip,subprocess,os,time,re,datetime
root=Path.cwd();state=json.load(open('/tmp/staged-minimal-api-state.json'));out=Path(state['evidence'])/'repair-pass-1b';out.mkdir(exist_ok=True)
env=os.environ.copy();env['RUST_TEST_THREADS']='1';env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms,performance';cargo=['cargo','+1.97.0'];results=[]
commands=[('fmt',cargo+['fmt','--all'],False),('doctests',cargo+['test','--offline','-p','staged-math','--features',features.replace(',performance',''),'--doc'],False),('library',cargo+['test','--offline','-p','staged-math','--features',features.replace(',performance',''),'--lib'],True)]
commands += [(p.stem,cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test',p.stem],True) for p in sorted((root/'tests/staged-math-consumer/tests').glob('*.rs'))]
failed={x['name'] for x in json.loads((Path(state['evidence'])/'all-preflight/report.json').read_text()) if x['exit_code']}
commands=[x for x in commands if x[0] in failed or x[0]=='fmt']
for name,command,clean in commands:
 start=time.monotonic();p=subprocess.run(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(out/(name+'.log.gz')).write_bytes(gzip.compress(p.stdout.encode(),mtime=0));counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed;',p.stdout);results.append(dict(name=name,command=command,exit_code=p.returncode,seconds=time.monotonic()-start,passed=sum(int(a) for a,b in counts),failed=sum(int(b) for a,b in counts)))
 (out/'report.json').write_text(json.dumps(results,indent=2)+'\n');print(name, 'PASS' if not p.returncode else 'FAIL',results[-1]['passed'],flush=True)
 if p.returncode:
  lines=p.stdout.splitlines();print('\n'.join(l for l in lines if l.startswith('error') or 'Error {' in l or 'FAILED' in l or 'panicked at' in l)[-2500:],flush=True)
 if clean:
  artifacts=subprocess.run(command+['--no-run','--message-format=json'],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
  if artifacts.returncode==0:
   for line in artifacts.stdout.splitlines():
    artifact=json.loads(line)
    if artifact.get('reason')=='compiler-artifact' and artifact.get('executable') and artifact.get('profile',{}).get('test'):
     exe=Path(artifact['executable']);assert exe.parent==root/'target/staged-build/debug/deps';exe.unlink(missing_ok=True)
 if 'could not compile' in p.stdout:break
raise SystemExit(any(r['exit_code'] for r in results))
