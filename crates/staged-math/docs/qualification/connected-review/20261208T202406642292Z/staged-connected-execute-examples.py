from pathlib import Path
import subprocess,json,os
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
command=['cargo','+1.97.0','build','--offline','-p','staged-math','--features',features,'--message-format=json']
result=subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
Path('/tmp/staged-connected-example-build.log').write_text(result.stderr+result.stdout)
if result.returncode: raise SystemExit(result.returncode)
artifacts=[item for line in result.stdout.splitlines() if (item:=json.loads(line)).get('reason')=='compiler-artifact' and item['target']['name']=='staged_math']
assert len(artifacts)==1
library=next(name for name in artifacts[0]['filenames'] if name.endswith('.rlib'))
command=['rustdoc','+1.97.0','--test','/tmp/staged-connected-examples.md','--edition=2024','--extern','staged_math='+library,'-L','dependency='+str(root/'target/staged-build/debug/deps'),'--test-args=--test-threads=1','-D','warnings']
print('RUN 12 connected examples against',library,flush=True)
result=subprocess.run(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
Path('/tmp/staged-connected-examples.log').write_text(result.stdout)
Path('/tmp/staged-connected-examples-command.json').write_text(json.dumps({'command':command,'exit_code':result.returncode,'artifact':artifacts[0]},indent=2)+'\n')
print(result.stdout,flush=True)
if result.returncode: raise SystemExit(result.returncode)
readme=list(command);readme[readme.index('/tmp/staged-connected-examples.md')]='crates/staged-math/README.md'
result=subprocess.run(readme,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
Path('/tmp/staged-connected-readme.log').write_text(result.stdout)
Path('/tmp/staged-connected-readme-command.json').write_text(json.dumps({'command':readme,'exit_code':result.returncode},indent=2)+'\n')
print(result.stdout,flush=True)
raise SystemExit(result.returncode)
