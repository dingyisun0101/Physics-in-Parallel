from pathlib import Path
import datetime,gzip,json,os,subprocess,time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence=root/'crates/staged-math/docs/qualification/ergonomics-surface'/stamp
evidence.mkdir(parents=True)
Path('/tmp/staged-ergo-evidence-path.txt').write_text(str(evidence))
environment=os.environ.copy()
environment.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
commands=[('math-cpu-doctests',['cargo','+1.97.0','test','--offline','-p','staged-math','--no-default-features','--features',features,'--doc']),('dses-precision-regression',['cargo','+1.97.0','test','--offline','--manifest-path',str(root.parent/'DSES-simulator/Cargo.toml'),'--lib','single_precision_rule_uses_its_own_arithmetic_and_indexed_mapping'])]
results=[]
print('Evidence:',evidence.relative_to(root),flush=True)
for name,command in commands:
 start=time.monotonic()
 result=subprocess.run(command,cwd=root,env=environment,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (evidence/(name+'.log.gz')).write_bytes(gzip.compress(result.stdout.encode(),mtime=0))
 results.append({'name':name,'command':command,'exit_code':result.returncode,'seconds':time.monotonic()-start})
 print(name+': '+('PASS' if result.returncode==0 else 'FAIL'),flush=True)
 (evidence/'report.json').write_text(json.dumps({'scope':'CPU documentation and focused downstream API regression; no GPU execution or performance measurements','commands':results,'all_passed':len(results)==len(commands) and all(x['exit_code']==0 for x in results)},indent=2)+'\n')
 if result.returncode:
  print(result.stdout,flush=True)
  raise SystemExit(result.returncode)
