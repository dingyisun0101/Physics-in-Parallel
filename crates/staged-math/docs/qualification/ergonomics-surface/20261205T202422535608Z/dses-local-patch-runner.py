from pathlib import Path
import gzip,json,os,subprocess,time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
evidence=Path(Path('/tmp/staged-ergo-evidence-path.txt').read_text().strip())
environment=os.environ.copy();environment.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
command=['cargo','+1.97.0','test','--offline','--config','patch.crates-io.physics_in_parallel.path="'+str(root)+'"','--manifest-path',str(root.parent/'DSES-simulator/Cargo.toml'),'--lib','single_precision_rule_uses_its_own_arithmetic_and_indexed_mapping']
start=time.monotonic();result=subprocess.run(command,cwd=root,env=environment,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(evidence/'dses-precision-regression-local-patch.log.gz').write_bytes(gzip.compress(result.stdout.encode(),mtime=0))
(evidence/'dses-local-patch-report.json').write_text(json.dumps({'scope':'Focused DSES regression using the existing approved local PiP test-branch dependency override','command':command,'exit_code':result.returncode,'seconds':time.monotonic()-start},indent=2)+'\n')
print(result.stdout[-5000:],flush=True);raise SystemExit(result.returncode)
