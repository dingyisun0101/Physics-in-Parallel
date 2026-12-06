"""Finalize completed construction-refactor evidence without modifying captured sources."""
from pathlib import Path
import gzip,hashlib,json,re,shutil,subprocess
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
state_path=Path('/tmp/staged-construction-refactor-state.json');state=json.loads(state_path.read_text())
out=Path(state['evidence']);regression=root/state['regression']

def completed_limits(name,destination):
    data=json.loads(Path(name).read_text());assert data['exit_code']==0 and 'usage' in data
    shutil.copyfile(name,destination);return data

reg=json.loads((regression/'report.json').read_text())
assert reg['all_passed'] and reg['source_unchanged_during_run']
assert reg['baseline_manifest_before']==reg['baseline_manifest_after']
reg['resource_limits']=completed_limits('/tmp/staged-construction-regression-limits.json',regression/'limits.json')
(regression/'report.json').write_text(json.dumps(reg,indent=2)+'\n')
for name,value in reg['source_sha256'].items():
    with (root/name).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==value,name
(out/'final-source.json').write_text(json.dumps(reg['source_sha256'],indent=2)+'\n')

preflight=Path('/tmp/staged-construction-preflight');pre=out/'preflight';pre.mkdir(exist_ok=True)
pre_report=json.loads((preflight/'report.json').read_text());assert pre_report['all_passed']
for log in preflight.glob('*.log'):(pre/(log.name+'.gz')).write_bytes(gzip.compress(log.read_bytes(),mtime=0))
pre_report['resource_limits']=completed_limits('/tmp/staged-construction-preflight-limits.json',pre/'limits.json')
(pre/'report.json').write_text(json.dumps(pre_report,indent=2)+'\n')
shutil.copyfile('/tmp/staged-construction-preflight.py',pre/'runner.py')

final=out/'final-checks';final_report=json.loads((final/'report.json').read_text());assert final_report['all_passed']
final_report['resource_limits']=completed_limits('/tmp/staged-construction-final-limits.json',final/'limits.json')
(final/'report.json').write_text(json.dumps(final_report,indent=2)+'\n')
shutil.copyfile('/tmp/staged-construction-final.py',final/'runner.py')
shutil.copyfile(__file__,out/'finalize.py')

# Existing consumer bodies must retain their numerical expectations. The sole
# non-import migration is a qualified native path whose longer name makes
# rustfmt split an if-expression call and insert its optional trailing comma.
files=subprocess.check_output(['git','diff','--name-only','--','tests/staged-math-consumer/tests','tests/staged-math-consumer/examples'],cwd=root,text=True).splitlines()
def body(text):
    text=re.sub(r'(?m)^\s*use\s+[^;]+;','',text)
    return ''.join(text.replace('scalar::native::ScalarValue','scalar::ScalarValue').split()).replace('},)','})')
for name in files:
    before=subprocess.check_output(['git','show',state['base_commit']+':'+name],cwd=root,text=True)
    assert body(before)==body((root/name).read_text()),name
native_before=subprocess.check_output(['git','show',state['base_commit']+':crates/staged-math/src/scalar/native.rs'],cwd=root,text=True)
native_after=(root/'crates/staged-math/src/scalar/native/value.rs').read_text()
def native_body(text):
    text='\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('//'))
    text=re.sub(r'(?m)^\s*use\s+[^;]+;','',text)
    return ''.join(text.replace('crate::scalar::ComplexValue','super::ComplexValue').split())
assert native_body(native_before)==native_body(native_after),'Native implementation changed beyond imports and relocation'

counts={item['name']:item for item in final_report['commands']}
ledger=json.loads((root/'tests/staged-math-consumer/public_effect_catalog.json').read_text())
cleanup=json.loads((regression/'cleanup.json').read_text());early=json.loads((out/'pre-regression-cleanup.json').read_text())
removed=sum(x['bytes_removed'] for record in [cleanup,early] for group in record.values() for x in group)
summary=dict(scope=state['scope'],base_commit=state['base_commit'],all_passed=True,
             cpu_tests=sum(x['passed'] for x in reg['commands']),cpu_failed=sum(x['failed'] for x in reg['commands']),cpu_ignored=sum(x['ignored'] for x in reg['commands']),
             consumer_suites=len(reg['consumer_suite_selection']['tests']),crate_doctests=counts['doctests']['passed'],readme_examples=counts['readme-examples']['passed'],
             workflow_fixture_tests=counts['workflow-fixture']['passed'],workflow_precisions=['f32','f64'],
             exports=ledger['exported_items'],effect_entries=ledger['classified'],effect_violations=ledger['violations'],
             native_api='staged_math::scalar::native::ScalarValue',old_root_export_removed=True,native_implementation_unchanged_except_imports_and_relocation=True,
             existing_consumer_files_with_unchanged_bodies=len(files),source_unchanged_during_regression=True,
             baseline_manifest_sha256=reg['baseline_manifest_after'],cleanup_bytes_discarded=removed,
             regression=str(regression.relative_to(root)),resource_fraction=0.30,limits='CPU correctness and repeated finite Workflow fixture; CUDA compilation only, no new GPU runtime or performance campaign')
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
link='../../refactor-foundation/'+regression.name
(out/'README.md').write_text(f'''# Construction refactor verification

Scalar/Vector/Matrix/Tensor now share one closed declaration function and one
exact-signature, lifecycle-checked atomic recipe attachment path. Compound roles
delegate to their authoritative numerical object. The obsolete internal builder
and duplicate frontend checks are removed; tensor attachment no longer copies
its axes solely to validate the recipe.

Advanced native values move to **scalar::native::ScalarValue**. The former
scalar::ScalarValue export is removed. Current consumers/examples use the explicit
boundary; its implementation stays private. The native implementation body is
identical apart from imports/relocation, and existing size/width/arithmetic proofs
pass. The Workflow consumer uses declare/attachment and explicit instantiate in
place of stale API spellings, preserving its series model and precision.

- Complete CPU regression: **{summary['cpu_tests']} passed, {summary['cpu_failed']} failed,
  {summary['cpu_ignored']} ignored**, all {summary['consumer_suites']} consumer suites plus library tests.
  The CUDA-only suite has zero runtime cases in this CPU configuration.
- **{summary['crate_doctests']} crate doctests and {summary['readme_examples']} README examples pass**,
  including rejection of the removed root export and private native implementation.
- The existing finite Workflow engine/socket/recording fixture passes in **f32
  and f64** with unchanged expected initial/final numerical values. Its output
  includes compilation and execution separately; it is not a performance result.
- Strict all-feature library/math-consumer Clippy, Workflow-consumer Clippy,
  eleven independent layer configurations, default native tests, warning-free
  default/all-feature docs, API/effect inventories and layer boundaries pass.
- The public inventory remains **{summary['exports']} exports and {summary['effect_entries']:,}
  signature/associated entries**. The moved native public path is intentionally
  breaking; operation names, numerical policies and unaffected categories remain.
- All {len(files)} modified existing math consumer files retain their executable
  bodies apart from native namespace qualification and formatting. No baseline
  values were modified or historical producers rerun; frozen assets verify before/after.
- Each heavy job ran serially with **9/32 CPU equivalents and 8 GiB RAM**, both
  below 30%. Final receipts retain actual peaks and usage. No new GPU runtime,
  performance, extended production study or stress campaign ran.
- Periodic cleanup discarded **{removed/1024**3:.2f} GiB cumulatively** of completed
  debug test executables/incremental artifacts. This is generated-artifact removal,
  not a claim of that much net disk reduction; shared dependencies/evidence remain.

See [CPU regression]({link}/report.json), [captured source archive]({link}/sources.tar.gz),
[CPU limits]({link}/limits.json), [final checks](final-checks/report.json),
[final limits](final-checks/limits.json), [preflight](preflight/report.json),
[preflight limits](preflight/limits.json), [summary](summary.json),
[source hashes](final-source.json), [regression cleanup]({link}/cleanup.json) and
[early cleanup](pre-regression-cleanup.json). Raw command logs remain compressed.
''')
state.update(status='All verification and evidence finalized; authorized commit/push next',verification=summary,active_regression_session=None)
state_path.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(summary,indent=2))
