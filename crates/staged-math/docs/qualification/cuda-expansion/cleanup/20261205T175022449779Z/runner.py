"""Remove only completed task debug artifacts and verify the final review boundary."""
from pathlib import Path
import json,shutil,datetime,subprocess,hashlib
r=Path.cwd();removed=[]
for base in [r/'target/staged-build/debug/deps',r/'target/staged-build/debug/examples']:
 if base.exists():
  for q in base.iterdir():
   if q.is_file() and q.stat().st_mode & 0o111 and q.suffix not in ['.so','.rlib','.rmeta']:
    removed.append({'path':str(q.relative_to(r)),'bytes':q.stat().st_size});q.unlink()
base=r/'target/staged-build/debug/incremental'
if base.exists():
 size=sum(q.stat().st_size for q in base.rglob('*') if q.is_file());shutil.rmtree(base);removed.append({'path':str(base.relative_to(r)),'bytes':size})
b=r/'crates/staged-math/docs/qualification/readiness';a=json.loads((b/json.loads((b/'latest.json').read_text())['report']).read_text());assert a['all_passed']
for name,sha in {**a['runtime_sha256'],**a['included_document_sha256']}.items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==sha,name
commands=[['python3','tests/migration/frozen.py','--verify-only'],['python3','/tmp/staged_cuda_link_review.py'],['python3','-m','py_compile','tests/staged-math-consumer/readiness_report.py'],['git','diff','--check']];checks=[]
for cmd in commands:
 x=subprocess.run(cmd,capture_output=True,text=True);checks.append({'command':cmd,'exit_code':x.returncode,'stdout':x.stdout,'stderr':x.stderr});print(x.stdout.strip(),flush=True);assert x.returncode==0
p=r/'crates/staged-math/docs/qualification/cuda-expansion/cleanup'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');p.mkdir(parents=True);v={'scope':'Final completed task debug executables/incremental cache only; source, SDK, release cache, frozen assets and all numerical evidence preserved.','removed':removed,'bytes':sum(q['bytes'] for q in removed),'current_runtime_and_included_documents_match_aggregate':True,'checks':checks,'all_passed':True};(p/'report.json').write_text(json.dumps(v,indent=2)+'\n');shutil.copyfile(__file__,p/'runner.py');Path('/tmp/staged-final-cleanup-path.txt').write_text(str(p));print('Reclaimed bytes',v['bytes'],p,flush=True)
