from pathlib import Path
import subprocess,time,json
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel');out=Path('/tmp/staged-connected-postflight');out.mkdir(exist_ok=True)
cargo=['cargo','+1.97.0'];features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
commands=[('final-cpu-doctests',cargo+['test','--offline','-p','staged-math','--features',features,'--doc','--','--test-threads=1']),('final-public-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps']),('final-public-api',['python3','tests/staged-math-consumer/audit_public_api.py']),('final-effects',['python3','tests/staged-math-consumer/audit_effects.py']),('final-legacy-map',['python3','tests/migration/audit_math_surface.py']),('final-frozen-assets',['python3','tests/migration/frozen.py','--verify-only']),('final-format',cargo+['fmt','--all','--','--check']),('final-diff',['git','diff','--check'])]
results=[]
for label,command in commands:
 print('START',label,flush=True);start=time.monotonic()
 with (out/(label+'.log')).open('w') as log: result=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 item={'label':label,'command':command,'exit_code':result.returncode,'elapsed_seconds':time.monotonic()-start};results.append(item)
 (out/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
 print('END',label,result.returncode,round(item['elapsed_seconds'],2),flush=True)
 if result.returncode:print((out/(label+'.log')).read_text()[-16000:],flush=True);raise SystemExit(result.returncode)
