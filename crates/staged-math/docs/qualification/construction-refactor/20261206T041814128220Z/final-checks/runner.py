"""Final construction-refactor static/docs and repeated Workflow fixture checks."""
from pathlib import Path
import gzip,json,os,re,subprocess,time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
state=json.loads(Path('/tmp/staged-construction-refactor-state.json').read_text());out=Path(state['evidence'])/'final-checks';out.mkdir(exist_ok=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
cargo=['cargo','+1.97.0'];features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
results=[]
def run(name,command,extra=None):
 started=time.monotonic();p=subprocess.run(command,cwd=root,env=env|(extra or {}),text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (out/(name+'.log.gz')).write_bytes(gzip.compress(p.stdout.encode(),mtime=0))
 counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored',p.stdout)
 results.append(dict(name=name,command=command,exit_code=p.returncode,seconds=time.monotonic()-started,passed=sum(int(x[0]) for x in counts),failed=sum(int(x[1]) for x in counts),ignored=sum(int(x[2]) for x in counts)))
 (out/'report.json').write_text(json.dumps(dict(commands=results,all_passed=False),indent=2)+'\n');print(name+': '+('PASS' if p.returncode==0 else 'FAIL'),flush=True)
 if p.returncode:print(p.stdout[-14000:],flush=True);raise SystemExit(p.returncode)
 return p.stdout
run('format',cargo+['fmt','-p','staged-math','-p','staged-math-consumer','-p','staged-consumer'])
run('library-clippy',cargo+['clippy','--offline','-p','staged-math','--all-features','--all-targets','--','-D','warnings'])
run('math-consumer-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--all-features','--all-targets','--','-D','warnings'])
run('workflow-consumer-clippy',cargo+['clippy','--offline','-p','staged-consumer','--features','math-workflow','--all-targets','--','-D','warnings'])
run('default-scalar-docs',cargo+['doc','--offline','-p','staged-math','--no-default-features','--no-deps'],{'RUSTDOCFLAGS':'-Dwarnings'})
run('all-feature-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps'],{'RUSTDOCFLAGS':'-Dwarnings'})
run('doctests',cargo+['test','--offline','-p','staged-math','--features',features,'--doc'])
build=run('readme-library',cargo+['build','--offline','-p','staged-math','--features',features,'--message-format=json'])
libs=[]
for line in build.splitlines():
 if not line.startswith('{'):continue
 a=json.loads(line)
 if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='staged_math':libs.extend(x for x in a.get('filenames',[]) if x.endswith('.rlib'))
assert len(libs)==1,libs
run('readme-examples',['rustdoc','+1.97.0','--test','crates/staged-math/README.md','--edition','2024','--extern','staged_math='+libs[0],'-L','dependency='+str(root/'target/staged-build/debug/deps')])
for name,script,args in [('api-generate','audit_public_api.py',['--write']),('api-check','audit_public_api.py',[]),('effect-generate','audit_effects.py',['--write']),('effect-check','audit_effects.py',[]),('boundaries','check_boundaries.py',[])]:run(name,['python3','tests/staged-math-consumer/'+script]+args)
run('workflow-fixture',cargo+['test','--offline','-p','staged-consumer','--features','math-workflow','--test','workflow','mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror','--','--exact'])
(out/'report.json').write_text(json.dumps(dict(commands=results,all_passed=True),indent=2)+'\n')
