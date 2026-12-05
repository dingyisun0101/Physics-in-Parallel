from pathlib import Path
import datetime,gzip,hashlib,json,os,shutil,subprocess,sys,tarfile,time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel');os.chdir(root)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'),CARGO_BUILD_JOBS='1')
base=root/'crates/staged-math/docs/qualification'
reports={
'performance_cpu':'performance-rounds/cpu/round-3/20261204T123607968636Z/report.json',
'performance_mixed':'performance-rounds/mixed/round-3/20261204T130033902715Z/report.json',
'cpu_correctness':'refactor-foundation/20261204T130619209165Z/report.json',
'public_docs':'refactor-final/20261204T130904375389Z/report.json'}
def run(name,cmd,family,device=False):
 before=set((base/family).glob('*/report.json'))
 record=Path('/tmp/staged-resumed-'+name+'-limits.json')
 command=['python3','tests/staged-math-consumer/limited_run.py','--record',str(record),'--',*cmd]
 result=subprocess.run(command,env=env);assert result.returncode==0,(name,result.returncode)
 added=set((base/family).glob('*/report.json'))-before;assert len(added)==1,added
 p=added.pop();d=json.loads(p.read_text());assert d['all_passed'];limits=json.loads(record.read_text());assert limits['exit_code']==0
 d['resource_limits']=limits;shutil.copyfile(record,p.parent/'resource-limits.json')
 if device:
  part=Path('/tmp/staged-resumed-gpu-device.json');d['gpu_partition']=json.loads(part.read_text());assert d['gpu_partition']['all_passed'] and d['gpu_partition']['shutdown']['exit_code']==0
  shutil.copyfile(part,p.parent/'gpu-partition.json');shutil.copyfile('/tmp/staged_gpu_partition.py',p.parent/'partition-runner.py');shutil.copytree(part.with_suffix('.mps-logs'),p.parent/'mps-logs')
 p.write_text(json.dumps(d,indent=2)+'\n');reports[name]=str(p.relative_to(base));print('FINAL GATE',name,p,flush=True)
if '--workflow-child' in sys.argv:
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');p=base/'workflow-final'/stamp;p.mkdir(parents=True)
 paths=[root/'Cargo.toml',root/'Cargo.lock']
 for folder in ['crates/staged-math','crates/staged-compute','vendor/cubecl-cpu','tests/staged-consumer']:
  paths.extend(q for q in (root/folder).rglob('*') if q.is_file() and 'qualification' not in q.parts and '__pycache__' not in q.parts)
 hashes={str(q.relative_to(root)):hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(set(paths))}
 with tarfile.open(p/'sources.tar.gz','w:gz') as a:
  for n in hashes:a.add(root/n,arcname=n)
 cmd=['cargo','+1.97.0','test','--offline','-j1','-p','staged-consumer','--features','math-workflow','--test','workflow','mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror','--','--exact','--test-threads=1']
 t=time.monotonic();r=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(p/'workflow.log.gz').write_bytes(gzip.compress(r.stdout.encode(),mtime=0));print(r.stdout[-5000:],flush=True)
 unchanged=all(hashlib.sha256((root/n).read_bytes()).hexdigest()==h for n,h in hashes.items());d={'all_passed':r.returncode==0 and unchanged,'source_unchanged_during_run':unchanged,'source_sha256':hashes,'command':cmd,'exit_code':r.returncode,'seconds':time.monotonic()-t,'scope':'One exact engine/socket/admission/recording integration test, f32 and f64, five iterations; no production study.'};(p/'report.json').write_text(json.dumps(d,indent=2)+'\n');shutil.copyfile(__file__,p/'runner.py');sys.exit(0 if d['all_passed'] else 1)
run('gpu',['python3','/tmp/staged_gpu_partition.py','--record','/tmp/staged-resumed-gpu-device.json','--','python3','/tmp/staged_gpu_serial.py'],'gpu-foundation',True)
run('downstream',['python3','tests/migration/staged_candidate.py','--cpus','0,2,4,6'],'downstream')
run('workflow',['python3',__file__,'--workflow-child'],'workflow-final')
paths={k:str(base.relative_to(root)/v) for k,v in reports.items()};Path('/tmp/staged-final-passing-reports.json').write_text(json.dumps(paths,indent=2)+'\n');print('ALL FINAL EXECUTION GATES PASSED',flush=True)
