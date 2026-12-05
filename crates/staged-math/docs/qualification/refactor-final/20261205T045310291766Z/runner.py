"""Refresh passing public/static checks with complete runtime source provenance."""
from pathlib import Path
import datetime,gzip,hashlib,json,shutil,subprocess,sys,tarfile,time
root=Path.cwd();sys.path.insert(0,str(root/'tests/staged-math-consumer'));import readiness_report as audit
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/refactor-final'/stamp;out.mkdir(parents=True)
old=root/'crates/staged-math/docs/qualification/refactor-final/20261204T130904375389Z/report.json';previous=json.loads(old.read_text())
paths=audit.runtime_files()
for source in [root/'crates/staged-math',root/'tests/staged-math-consumer']:
 paths.extend(q for q in source.rglob('*') if q.is_file() and 'qualification' not in q.parts and '__pycache__' not in q.parts)
hashes={str(p.relative_to(root)):audit.digest(p) for p in sorted(set(paths))}
with tarfile.open(out/'sources.tar.gz','w:gz') as a:
 for n in hashes:a.add(root/n,arcname=n)
report={'format':'staged.public-checks.v2','all_passed':False,'source_sha256':hashes,'commands':[],'scope':'Same public/static checks, refreshed to capture all runtime manifests and source; no performance measurements','previous_report':str(old.relative_to(root))}
for command in previous['commands']:
 name=command['name'];cmd=command['command'];t=time.monotonic();r=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(out/(name+'.log.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));report['commands'].append({'name':name,'command':cmd,'exit_code':r.returncode,'seconds':time.monotonic()-t});(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(name,r.returncode,flush=True)
 if r.returncode:print(r.stdout[-9000:],flush=True);raise SystemExit(r.returncode)
report['source_unchanged_during_run']=all(audit.digest(root/n)==sha for n,sha in hashes.items());report['all_passed']=report['source_unchanged_during_run'];(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copyfile(__file__,out/'runner.py');print(out/'report.json',flush=True)
