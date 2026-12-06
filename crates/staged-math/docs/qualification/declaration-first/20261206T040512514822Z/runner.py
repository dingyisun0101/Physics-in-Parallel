"""Serial declaration-first documentation/contract gate; no numerical baseline producer."""
from pathlib import Path
import gzip,hashlib,importlib.util,json,os,re,shutil,subprocess,tarfile,time

root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
state=json.loads(Path('/tmp/staged-declaration-first-state.json').read_text())
out=Path(state['evidence']);shutil.copyfile(__file__,out/'runner.py')
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
cargo=['cargo','+1.97.0'];features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
record=Path('/tmp/staged-declaration-first-limits.json')
report={'scope':state['scope'],'base_commit':state['base_commit'],'commands':[],'all_passed':False,'gpu_runtime_executed':False,'performance_executed':False}

def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def save():
    report['resource_limits']=json.loads(record.read_text())
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

def run(name,command,extra=None):
    started=time.monotonic();result=subprocess.run(command,cwd=root,env=env|(extra or {}),text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/(name+'.log.gz')).write_bytes(gzip.compress(result.stdout.encode(),mtime=0))
    counts=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored',result.stdout)
    entry={'name':name,'command':command,'exit_code':result.returncode,'seconds':time.monotonic()-started,'passed':sum(int(x[0]) for x in counts),'failed':sum(int(x[1]) for x in counts),'ignored':sum(int(x[2]) for x in counts)}
    report['commands'].append(entry);save();print(name+': '+('PASS' if result.returncode==0 else 'FAIL')+f" ({entry['passed']} tests)",flush=True)
    if result.returncode:print(result.stdout[-12000:],flush=True);raise SystemExit(result.returncode)
    return result.stdout

# Source changes are documentation only; preserve native ABI and executable code.
changed=subprocess.check_output(['git','diff','--name-only','--','crates/staged-math/src'],cwd=root,text=True).splitlines()
for name in changed:
    before=subprocess.check_output(['git','show',state['base_commit']+':'+name],cwd=root,text=True)
    def code(text):return '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith(('///','//!')))
    assert code(before)==code((root/name).read_text()),name
report['documentation_only_rust_changes']=changed
run('format',cargo+['fmt','--check','-p','staged-math','-p','staged-math-consumer'])
run('all-feature-library-clippy',cargo+['clippy','--offline','-p','staged-math','--all-features','--all-targets','--','-D','warnings'])
run('all-feature-consumer-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--all-features','--all-targets','--','-D','warnings'])
run('independent-native-clippy',cargo+['clippy','--offline','-p','staged-math','--no-default-features','--','-D','warnings'])
run('independent-scalar-consumer',cargo+['clippy','--offline','-p','staged-math-consumer','--no-default-features','--features','scalar-cpu','--test','unified_declaration','--','-D','warnings'])
run('independent-native-docs',cargo+['doc','--offline','-p','staged-math','--no-default-features','--no-deps'],{'RUSTDOCFLAGS':'-Dwarnings'})
run('all-feature-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps'],{'RUSTDOCFLAGS':'-Dwarnings'})
run('api-generate',['python3','tests/staged-math-consumer/audit_public_api.py','--write'])
run('api-check',['python3','tests/staged-math-consumer/audit_public_api.py'])
run('effects-generate',['python3','tests/staged-math-consumer/audit_effects.py','--write'])
run('effects-check',['python3','tests/staged-math-consumer/audit_effects.py'])
run('boundaries',['python3','tests/staged-math-consumer/check_boundaries.py'])
for name in ['tests/staged-math-consumer/public_api_catalog.json','tests/staged-math-consumer/public_effect_catalog.json']:
    before=subprocess.check_output(['git','show',state['base_commit']+':'+name],cwd=root)
    assert before==(root/name).read_bytes(),name
report['public_signatures_and_effect_ledger_unchanged']=True

paths=[]
for directory in ['crates/staged-math','crates/staged-compute','vendor/cubecl-cpu','tests/staged-math-consumer']:
    paths.extend(path for path in (root/directory).rglob('*') if path.is_file() and 'qualification' not in path.parts and '__pycache__' not in path.parts)
paths.extend(root/name for name in ['Cargo.toml','Cargo.lock'])
hashes={str(path.relative_to(root)):digest(path) for path in sorted(set(paths))}
(out/'final-source.json').write_text(json.dumps(hashes,indent=2)+'\n')
with tarfile.open(out/'sources.tar.gz','w:gz') as archive:
    for name in hashes:archive.add(root/name,arcname=name)
report['source_sha256']=hashes
report['baseline_manifest_before']=digest(root/'tests/migration/baselines/manifest.json')
run('frozen-before',['python3','tests/migration/frozen.py','--verify-only'])
run('doctests',cargo+['test','--offline','-p','staged-math','--features',features,'--doc'])

# Build/query the exact library used by the standalone README documentation test.
build=run('readme-library',cargo+['build','--offline','-p','staged-math','--features',features,'--message-format=json'])
artifacts=[]
for line in build.splitlines():
    if not line.startswith('{'):continue
    artifact=json.loads(line)
    if artifact.get('reason')=='compiler-artifact' and artifact.get('target',{}).get('name')=='staged_math':
        artifacts.extend(path for path in artifact.get('filenames',[]) if path.endswith('.rlib'))
assert len(artifacts)==1,artifacts
run('readme-examples',['rustdoc','+1.97.0','--test','crates/staged-math/README.md','--edition','2024','--extern','staged_math='+artifacts[0],'-L','dependency='+str(root/'target/staged-build/debug/deps')])

spec=importlib.util.spec_from_file_location('cleanup',root/'tests/staged-math-consumer/qualify_algebra.py');cleanup=importlib.util.module_from_spec(spec);spec.loader.exec_module(cleanup)
removed={'executables':[],'incremental':[]}
for suite in ['unified_declaration','recipe_grammar','in_place_lifecycle','containers','native']:
    command=cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test',suite]
    run(suite,command)
    artifacts=subprocess.check_output(command+['--no-run','--message-format=json'],cwd=root,env=env,text=True,stderr=subprocess.DEVNULL)
    for line in artifacts.splitlines():
        artifact=json.loads(line)
        if artifact.get('reason')=='compiler-artifact' and artifact.get('executable') and artifact.get('profile',{}).get('test'):
            path=Path(artifact['executable']).resolve();assert path.parent==(root/'target/staged-build/debug/deps').resolve()
            removed['executables'].append({'path':str(path.relative_to(root)),'bytes_removed':path.stat().st_size,'sha256':digest(path)});path.unlink()
    removed['incremental'].extend(cleanup.prune_test_incremental(suite))
removed['incremental'].extend(cleanup.prune_test_incremental('staged_math'))
(out/'cleanup.json').write_text(json.dumps(removed,indent=2)+'\n')
run('frozen-after',['python3','tests/migration/frozen.py','--verify-only'])
report['source_unchanged_during_tests']=all(digest(root/name)==value for name,value in hashes.items())
report['baseline_manifest_after']=digest(root/'tests/migration/baselines/manifest.json')
report['all_passed']=report['source_unchanged_during_tests'] and report['baseline_manifest_before']==report['baseline_manifest_after'] and all(x['exit_code']==0 for x in report['commands'])
save();print('Final result: '+('PASS' if report['all_passed'] else 'FAIL'),flush=True)
raise SystemExit(0 if report['all_passed'] else 1)
