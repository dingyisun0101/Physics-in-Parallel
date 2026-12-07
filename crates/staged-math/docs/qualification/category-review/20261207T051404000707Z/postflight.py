from pathlib import Path
import os,subprocess,json,time,gzip
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel');out=Path('/tmp/staged-reviewed-postflight');out.mkdir(exist_ok=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'),RUST_TEST_THREADS='1')
commands=[('all-feature-clippy',['cargo','+1.97.0','clippy','--offline','-p','staged-math','-p','staged-math-consumer','--all-features','--all-targets','--','-D','warnings']),('all-feature-docs',['cargo','+1.97.0','doc','--offline','-p','staged-math','--all-features','--no-deps']),('api-check',['python3','tests/staged-math-consumer/audit_public_api.py']),('effect-check',['python3','tests/staged-math-consumer/audit_effects.py']),('completion-cases',['python3','tests/staged-math-consumer/audit_operation_completion.py']),('downstream-frozen',['python3','-u','tests/migration/staged_candidate.py'])]
results=[]
for name,command in commands:
 start=time.monotonic();p=subprocess.run(command,cwd=root,env=env|({'RUSTDOCFLAGS':'-Dwarnings'} if name.endswith('docs') else {}),text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (out/(name+'.log.gz')).write_bytes(gzip.compress(p.stdout.encode(),mtime=0));results.append(dict(name=name,command=command,exit_code=p.returncode,seconds=time.monotonic()-start))
 (out/'report.json').write_text(json.dumps(dict(commands=results,all_passed=False),indent=2)+'\n');print(name+': '+('PASS' if p.returncode==0 else 'FAIL'),flush=True)
 if name=='downstream-frozen' or p.returncode:print(p.stdout[-18000:],flush=True)
 if p.returncode:raise SystemExit(p.returncode)
(out/'report.json').write_text(json.dumps(dict(commands=results,all_passed=True),indent=2)+'\n')
