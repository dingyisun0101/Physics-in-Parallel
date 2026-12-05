"""Exercise one distinct downstream API review round under the parent resource limiter."""
from pathlib import Path
import argparse,datetime,gzip,hashlib,json,os,re,subprocess,sys,tarfile,time
p=argparse.ArgumentParser();p.add_argument('--round',type=int,choices=[1,2,3],required=True);p.add_argument('--resource-record',type=Path,required=True);p.add_argument('--repos',nargs='+',choices=['OmniFluid','DSES-simulator','fandong'],default=['OmniFluid','DSES-simulator','fandong']);args=p.parse_args()
root=Path.cwd();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/ergonomics'/f'round-{args.round}'/stamp;out.mkdir(parents=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'),RAYON_NUM_THREADS='1',RUST_TEST_THREADS='1',OMP_NUM_THREADS='1')
focus={1:'Declaration, configuration/input loading and once-only initialization',2:'Concrete model kernels, reusable caches, views and operation grammar',3:'Whole application lifecycle, persistence, restoration, errors and integration'}[args.round]
report={'format':'staged.downstream-ergonomics-round.v1','round':args.round,'focus':focus,'applications':{},'all_passed':False,'resource_record':str(args.resource_record)}
baseline=root/'tests/migration/baselines/manifest.json';report['baseline_before']=hashlib.sha256(baseline.read_bytes()).hexdigest();print('Evidence:',out,flush=True)
for repository in args.repos:
 source=root.parent/repository
 paths=sorted(path for path in source.rglob('*') if path.is_file() and '.git' not in path.parts and 'target' not in path.parts and (path.suffix=='.rs' or path.name in ['Cargo.toml','Cargo.lock','PIP-MIGRATION.md']))
 hashes={str(path.relative_to(source)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
 with tarfile.open(out/(repository+'-sources.tar.gz'),'w:gz') as archive:
  for path in paths:archive.add(path,arcname=str(path.relative_to(source)))
 cargo=['cargo','+1.97.0'];patch=['--config',f'patch.crates-io.physics_in_parallel.path="{root}"']
 if args.round==1:selection={'OmniFluid':['--test','initialization_config'],'DSES-simulator':['--test','initialization_source'],'fandong':['-p','fandong-core','--test','core']}[repository]
 elif args.round==2:selection={'OmniFluid':['--lib'],'DSES-simulator':['--lib'],'fandong':['-p','fandong-core','--lib','--test','core']}[repository]
 else:selection=['--workspace','--lib','--tests']
 commands=[('format',['cargo','+1.97.0','fmt','--check']),('tests',cargo+['test']+patch+['--release','--offline','-j1']+selection)]
 if args.round==3:commands.insert(1,('strict-clippy',cargo+['clippy']+patch+['--offline','--workspace','--all-targets','-j1','--','-D','warnings']))
 app={'source_sha256':hashes,'commands':[]};report['applications'][repository]=app
 for name,command in commands:
  start=time.monotonic();r=subprocess.run(command,cwd=source,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(out/(repository+'-'+name+'.log.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored',r.stdout);app['commands'].append({'name':name,'command':command,'exit_code':r.returncode,'seconds':time.monotonic()-start,'passed':sum(int(c[0]) for c in counts),'failed':sum(int(c[1]) for c in counts),'ignored':sum(int(c[2]) for c in counts)});(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(repository,name,'PASS' if not r.returncode else 'FAIL',app['commands'][-1]['passed'],flush=True)
  if r.returncode:print(r.stdout[-14000:],flush=True);sys.exit(r.returncode)
 app['source_unchanged_during_run']=all(hashlib.sha256((source/name).read_bytes()).hexdigest()==sha for name,sha in hashes.items())
 if not app['source_unchanged_during_run']:raise RuntimeError('Downstream source changed while being qualified: '+repository)
report['baseline_after']=hashlib.sha256(baseline.read_bytes()).hexdigest();report['all_passed']=report['baseline_before']==report['baseline_after'];(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'runner.py').write_text(Path(__file__).read_text());print(out/'report.json',flush=True)
