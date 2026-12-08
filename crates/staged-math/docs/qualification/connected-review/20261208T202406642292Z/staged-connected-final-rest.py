from pathlib import Path
import subprocess, json, time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
out=Path('/tmp/staged-connected-final-checks');out.mkdir(exist_ok=True)
cargo=['cargo','+1.97.0'];features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
commands=[('format',cargo+['fmt','--all','--','--check']),('cpu-spatial-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--features',features,'--test','spatial','--','-D','warnings']),('public-api-regenerate',['python3','tests/staged-math-consumer/audit_public_api.py','--write']),('effects-regenerate',['python3','tests/staged-math-consumer/audit_effects.py','--write']),('public-api',['python3','tests/staged-math-consumer/audit_public_api.py']),('effects',['python3','tests/staged-math-consumer/audit_effects.py']),('boundaries',['python3','tests/staged-math-consumer/check_boundaries.py']),('operation-completion',['python3','tests/staged-math-consumer/audit_operation_completion.py']),('api-reduction',['python3','tests/staged-math-consumer/review_api_reduction.py','--output','/tmp/staged-connected-api-review.json']),('legacy-map',['python3','tests/migration/audit_math_surface.py']),('frozen-assets-before',['python3','tests/migration/frozen.py','--verify-only']),('connected-examples',['python3','/tmp/staged-connected-execute-examples.py']),('downstream',['python3','tests/migration/staged_candidate.py','--cpus','0,1,2,3']),('frozen-assets-after',['python3','tests/migration/frozen.py','--verify-only'])]
previous=json.loads((out/'checks.json').read_text())
successful={item['label'] for item in previous if item['exit_code']==0}
commands=[(label,command) for label,command in commands if label not in successful]
results=[item for item in previous if item['exit_code']==0]
for label,command in commands:
 print('START',label,flush=True);start=time.monotonic()
 with (out/(label+'.log')).open('w') as log: result=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 item={'label':label,'command':command,'exit_code':result.returncode,'elapsed_seconds':time.monotonic()-start};results.append(item)
 (out/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
 print('END',label,result.returncode,round(item['elapsed_seconds'],2),flush=True)
 if result.returncode:
  print((out/(label+'.log')).read_text()[-16000:],flush=True);raise SystemExit(result.returncode)
