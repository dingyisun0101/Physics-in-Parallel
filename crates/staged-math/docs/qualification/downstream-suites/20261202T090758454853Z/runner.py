"""Serial full downstream regressions; run only through the 20% limiter."""
from pathlib import Path
import datetime,gzip,hashlib,json,os,subprocess,tarfile,sys
root=Path.cwd()
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence=root/'crates/staged-math/docs/qualification/downstream-suites'/stamp
evidence.mkdir(parents=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'),RUST_TEST_THREADS='1')
report={'applications':{},'all_passed':False,'scope':'full current application library/integration and Workflow tests; no old producer, baseline regeneration or production campaign'}
for repository in ['OmniFluid','DSES-simulator','fandong']:
    source=root.parent/repository
    commands=[['cargo','+1.97.0','fmt','--all','--check'],
      ['cargo','+1.97.0','clippy','--config',f'patch.crates-io.physics_in_parallel.path="{root}"','--offline','--workspace','--all-targets','-j1','--','-D','warnings'],
      ['cargo','+1.97.0','test','--config',f'patch.crates-io.physics_in_parallel.path="{root}"','--release','--offline','--workspace','--lib','--tests','-j1']]
    # Formatting is an authorized reversible source change; capture the source after it.
    subprocess.run(['cargo','+1.97.0','fmt','--all'],cwd=source,env=env,check=True)
    paths=sorted(path for path in source.rglob('*') if path.is_file() and '.git' not in path.parts and 'target' not in path.parts and (path.suffix=='.rs' or path.name in ['Cargo.toml','Cargo.lock']))
    hashes={str(path.relative_to(source)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with tarfile.open(evidence/(repository+'-sources.tar.gz'),'w:gz') as archive:
        for path in paths:archive.add(path,arcname=str(path.relative_to(source)))
    app={'commands':[],'source_sha256':hashes};report['applications'][repository]=app
    for index,command in enumerate(commands):
        print(repository,index,command,flush=True)
        result=subprocess.run(command,cwd=source,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (evidence/(repository+f'-{index}.log.gz')).write_bytes(gzip.compress(result.stdout,mtime=0))
        app['commands'].append({'command':command,'exit_code':result.returncode})
        (evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if result.returncode:
            print(result.stdout.decode(errors='replace')[-18000:],flush=True);print(evidence,flush=True);sys.exit(result.returncode)
        print(repository,index,'PASS',flush=True)
    app['source_unchanged_during_run']=all(hashlib.sha256((source/path).read_bytes()).hexdigest()==sha for path,sha in hashes.items())
    if not app['source_unchanged_during_run']:raise RuntimeError('Source or lock changed during downstream test')
report['all_passed']=True
(evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(evidence/'report.json',flush=True)
