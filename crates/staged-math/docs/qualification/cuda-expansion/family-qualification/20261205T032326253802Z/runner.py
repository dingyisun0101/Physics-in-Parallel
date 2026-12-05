"""Retain source-stable development device gates and their actual command results."""
from pathlib import Path
import datetime,gzip,hashlib,json,os,shutil,subprocess,sys,tarfile,time
root=Path.cwd();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/cuda-expansion/family-qualification'/stamp;out.mkdir(parents=True)
paths=[root/'Cargo.toml',root/'Cargo.lock']
for folder in ['crates/staged-math','crates/staged-compute','vendor/cubecl-cpu']:
 paths.extend(p for p in (root/folder).rglob('*') if p.is_file() and 'qualification' not in p.parts and '__pycache__' not in p.parts)
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
with tarfile.open(out/'sources.tar.gz','w:gz') as archive:
 for name in hashes:archive.add(root/name,arcname=name)
env=os.environ.copy();manifest=json.loads((root/'target/cuda-libraries/runtime-manifest.json').read_text());env['STAGED_CUDA_MEASURE']='1';env['LD_LIBRARY_PATH']=':'.join(manifest['library_directories'])+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
cargo=['cargo','+1.97.0','test','--release','--offline','-j1'];commands=[('external-interop',cargo+['-p','staged-compute','--features','cuda','--lib','execution::kernel::cuda::tests::vendor_scope_uses_managed_addresses_and_restores_thread_context','--','--include-ignored','--test-threads=1','--nocapture']),('real-primitives',cargo+['-p','staged-math','--no-default-features','--features','cuda,tensor,transforms,sparse,structures','--lib','cuda','--','--include-ignored','--test-threads=1','--nocapture'])]
if '--only-real' in sys.argv: commands=[entry for entry in commands if entry[0]=='real-primitives']
report={'all_passed':False,'scope':'Focused actual-device primitives and scoped interop; expansion remains incomplete','source_sha256':hashes,'runtime_libraries':manifest,'commands':[]};print('EVIDENCE',out,flush=True)
for name,command in commands:
 t=time.monotonic();result=subprocess.run(command,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(out/(name+'.log.gz')).write_bytes(gzip.compress(result.stdout.encode(),mtime=0));report['commands'].append({'name':name,'command':command,'exit_code':result.returncode,'seconds':time.monotonic()-t});(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(name,result.returncode,result.stdout[-3500:],flush=True)
 if result.returncode:sys.exit(result.returncode)
report['measurements']=[json.loads(line.split('CUDA_MEASUREMENT ',1)[1]) for line in result.stdout.splitlines() if 'CUDA_MEASUREMENT ' in line];report['source_unchanged_during_run']=all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in hashes.items());report['all_passed']=report['source_unchanged_during_run'];(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');shutil.copyfile(__file__,out/'runner.py');print('DEVICE FOUNDATION PASSED',out,flush=True)
