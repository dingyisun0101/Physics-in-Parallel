from pathlib import Path
import datetime,gzip,hashlib,json,os,subprocess,sys,time
root=Path.cwd();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/refactor-final'/stamp;out.mkdir(parents=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'),RUSTDOCFLAGS='-D warnings')
features='cpu,sparse,serde,structures,algorithms,formulations,transforms,random-streams'
cargo=['cargo','+1.97.0'];commands=[('format',cargo+['fmt','--all','--check']),('public-examples',cargo+['test','--offline','-p','staged-math','--features',features,'--doc']),('native-docs',cargo+['test','--offline','-p','staged-math','--no-default-features','--doc']),('cuda-static',cargo+['clippy','--offline','-p','staged-math-consumer','--all-features','--all-targets','--','-D','warnings']),('public-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps']),('api-record',['python3','tests/staged-math-consumer/audit_public_api.py','--write']),('api-check',['python3','tests/staged-math-consumer/audit_public_api.py']),('diff-check',['git','diff','--check'])]
paths=[p for folder in ['crates/staged-math/src','crates/staged-compute/src','vendor/cubecl-cpu/src'] for p in (root/folder).rglob('*.rs')]+[root/'Cargo.lock',root/'crates/staged-math/docs/TUTORIAL.md',root/'crates/staged-math/docs/WORKING-STORAGE.md']
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths};report={'format':'staged.phase1-public-gate.v1','source_sha256':hashes,'commands':[],'all_passed':False}
print('Evidence:',out,flush=True)
for name,command in commands:
 start=time.monotonic();r=subprocess.run(command,cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(out/(name+'.log.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));report['commands'].append({'name':name,'command':command,'exit_code':r.returncode,'seconds':time.monotonic()-start});(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(name, 'PASS' if not r.returncode else 'FAIL',flush=True)
 if r.returncode:print(r.stdout[-16000:],flush=True);sys.exit(r.returncode)
report['source_unchanged_during_run']=all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in hashes.items());report['all_passed']=report['source_unchanged_during_run'];(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'runner.py').write_text(Path(__file__).read_text());print(out/'report.json',flush=True)
