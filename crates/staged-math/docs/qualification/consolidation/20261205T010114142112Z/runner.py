"""Focused status/tooling checks after runtime qualification; no benchmark reruns."""
from pathlib import Path
import datetime,gzip,json,os,re,shutil,subprocess,time
root=Path.cwd();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/consolidation'/stamp;out.mkdir(parents=True)
commands=[('python-syntax',['python3','-m','py_compile','tests/staged-math-consumer/readiness_report.py','tests/staged-math-consumer/verify_evidence.py']),('retained-evidence',['python3','tests/staged-math-consumer/verify_evidence.py']),('boundaries',['python3','tests/staged-math-consumer/check_boundaries.py']),('public-api',['python3','tests/staged-math-consumer/audit_public_api.py']),('format',['cargo','+1.97.0','fmt','--all','--check']),('whitespace',['git','diff','--check'])]
report={'scope':'Final documentation and evidence-tool consolidation; qualified numerical runtime unchanged; no measurement reruns','all_passed':False,'commands':[]}
for name,command in commands:
 t=time.monotonic();r=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(out/(name+'.log.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));report['commands'].append({'name':name,'command':command,'exit_code':r.returncode,'seconds':time.monotonic()-t});(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(name,r.returncode,r.stdout[-4500:],flush=True)
 if r.returncode:raise SystemExit(r.returncode)
files=['READINESS.md','REFACTOR-EXECUTION.md','PERFORMANCE.md','PERFORMANCE-HISTORY.md','REFACTOR-HISTORY.md','PROGRESS.md','COVERAGE.md','DOWNSTREAM-CHANGES.md']
checked=[]
for name in files:
 p=root/'crates/staged-math/docs'/name
 for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  target=target.split('#')[0].strip('<>')
  if not target or '://' in target or target.startswith('mailto:'):continue
  resolved=p.parent/target;assert resolved.exists(),(p,target)
  checked.append({'document':name,'target':target})
report.update(all_passed=True,local_links_checked=checked);(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copyfile(__file__,out/'runner.py');print('CONSOLIDATION PASS',out,flush=True)
