from pathlib import Path
import subprocess,json,os,gzip,datetime,shutil,hashlib,re,sys
root=Path.cwd();out=root/'crates/staged-math/docs/qualification/cuda-expansion/diagnosis'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
binary=root/'target/staged-build/release/examples/native_facade_diagnosis';env=os.environ.copy();env.update(STAGED_BENCHMARK_MODE='cpu',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');runs=[]
for i in [1,2]:
 r=subprocess.run(['taskset','-c','0',str(binary)],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env);(out/f'run-{i}.stdout.gz').write_bytes(gzip.compress(r.stdout.encode(),mtime=0));(out/f'run-{i}.stderr.gz').write_bytes(gzip.compress(r.stderr.encode(),mtime=0));rows=[json.loads(s) for s in r.stdout.splitlines() if s.startswith('{')];miss=[v for v in rows if not v['facade_budget_pass']];runs.append({'exit_code':r.returncode,'cases':len(rows),'misses':miss});print('INLINED OVERFLOW CANDIDATE',i,'cases',len(rows),'misses',len(miss),flush=True)
names=subprocess.check_output(['nm','-C',str(binary)],text=True)
for kind in ['facade','checked']:
 pattern=rf'([0-9a-f]+) t native_facade_diagnosis::{kind}_kernel::<isize(?:, 0)?>'
 m=re.search(pattern,names);assert m,kind;address=int(m[1],16);dump=subprocess.check_output(['objdump','-d','-C',f'--start-address={address}',f'--stop-address={address+256}',str(binary)]);(out/f'{kind}-isize-after.asm.gz').write_bytes(gzip.compress(dump,mtime=0))
for name in ['tests/staged-math-consumer/examples/native_facade_diagnosis.rs','tests/staged-math-consumer/examples/native_performance.rs','crates/staged-math/src/scalar/representation/primitives.rs','crates/staged-math/src/error/diagnostic.rs']:
 target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,target)
shutil.copyfile('/tmp/staged-overflow-inline-candidate-limits.json',out/'build-resource-limits.json');(out/'build.log.gz').write_bytes(gzip.compress(Path('/tmp/staged-overflow-inline-candidate-build.log').read_bytes(),mtime=0));shutil.copyfile(__file__,out/'runner.py')
passed=all(v['exit_code']==0 and v['cases']==48 and not v['misses'] for v in runs);report={'scope':'Two predeclared full-precision singleton destination diagnostic runs after inlined diagnostic construction, scalar-only build; diagnostic only, not a complete performance round.','runs':runs,'executable_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'all_passed':passed};(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');(root/'tests/staged-math-consumer/examples/native_facade_diagnosis.rs').unlink();Path('/tmp/staged-overflow-candidate-path.txt').write_text(str(out));print(out,flush=True);sys.exit(0 if passed else 1)
