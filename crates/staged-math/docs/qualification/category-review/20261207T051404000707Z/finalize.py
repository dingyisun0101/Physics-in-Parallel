from pathlib import Path
import datetime,gzip,hashlib,json,re,shutil,subprocess,os
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
post=Path('/tmp/staged-reviewed-postflight');post_report=json.loads((post/'report.json').read_text());assert post_report['all_passed']
limits=json.loads(Path('/tmp/staged-reviewed-postflight-limits.json').read_text());assert limits['exit_code']==0
cpu=root/'crates/staged-math/docs/qualification/refactor-foundation/20261207T045936924180Z';cpu_report=json.loads((cpu/'report.json').read_text());assert cpu_report['all_passed'] and cpu_report['source_unchanged_during_run']
pre=Path('/tmp/staged-reviewed-preflight');pre_report=json.loads((pre/'report.json').read_text());assert pre_report['all_passed']
downstream=root/'crates/staged-math/docs/qualification/downstream/20261207T050554724904Z';down_report=json.loads((downstream/'report.json').read_text());assert down_report['all_passed']
checks=sum(len(app['checks']) for app in down_report['applications'].values());assert checks==36
assert not down_report['policy']['old_source_built']
selected={path:value for path,value in cpu_report['source_sha256'].items() if path.endswith('.rs') or path in ['Cargo.toml','Cargo.lock'] or path.endswith('/Cargo.toml') or path.endswith('.py')}
assert all(digest(root/path)==value for path,value in selected.items()),'Qualified runtime/test source changed'
manifest=digest(root/'tests/migration/baselines/manifest.json');assert manifest==cpu_report['baseline_manifest_before']==cpu_report['baseline_manifest_after']
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/category-review'/stamp;out.mkdir(parents=True)
shutil.copytree(pre,out/'preflight');shutil.copytree(post,out/'postflight');shutil.copyfile('/tmp/staged-reviewed-preflight5-limits.json',out/'preflight/resource-limits.json');shutil.copyfile('/tmp/staged-reviewed-postflight-limits.json',out/'postflight/resource-limits.json');shutil.copyfile('/tmp/staged-reviewed-git-before-final.json',out/'repositories.json');shutil.copyfile('/tmp/staged-reviewed-finalize.py',out/'finalize.py')
for name,path in [('preflight.py','/tmp/staged-reviewed-preflight.py'),('postflight.py','/tmp/staged-reviewed-postflight.py')]:shutil.copyfile(path,out/name)
subprocess.run(['python3','tests/staged-math-consumer/review_api_reduction.py','--baseline','1979b5675202f6ddd6f64ea77d4069a0b9e8d374','--output',str(out/'api-review.json')],cwd=root,check=True)
cleanup=[]
executables=set()
for f in (pre/'scalar-only-tests.log.gz',pre/'workflow-fixture.log.gz'):
 text=gzip.decompress(f.read_bytes()).decode();executables.update(root/path for path in re.findall(r'Running [^\n]+ \((target/[^)\n]+)\)',text))
for f in downstream.glob('*-build-artifacts.jsonl.gz'):
 for line in gzip.decompress(f.read_bytes()).decode().splitlines():
  a=json.loads(line)
  if a.get('reason')=='compiler-artifact' and a.get('executable') and a.get('profile',{}).get('test'):executables.add(Path(a['executable']))
for p in (root/'target/staged-build/debug/deps').glob('reviewed_api-*'):
 if not p.suffix and p.is_file() and os.access(p,os.X_OK):executables.add(p)
for path in sorted(executables):
 path=path.resolve();assert path.is_relative_to(root/'target/staged-build')
 if path.is_file():
  cleanup.append(dict(path=str(path.relative_to(root)),bytes_removed=path.stat().st_size,sha256=digest(path),reason='completed task test executable; source, baseline and results retained'));path.unlink()
(out/'cleanup.json').write_text(json.dumps(cleanup,indent=2)+'\n')
report=dict(format='staged-math.category-review.v1',base_revision='1979b5675202f6ddd6f64ea77d4069a0b9e8d374',branch='codex/scalar-preparation-test',scope=['operation-first destination-last typed completion','identity-preserving recipe operands and rectangular exact-token arrays','explicit finite-dimensional linear geometry and canonical metric persistence'],cpu_report=str(cpu.relative_to(root)/'report.json'),downstream_report=str(downstream.relative_to(root)/'report.json'),cpu_tests=sum(c['passed'] for c in cpu_report['commands']),default_scalar_tests=next(c['passed'] for c in pre_report['commands'] if c['name']=='scalar-only-tests'),doctests=next(c['passed'] for c in pre_report['commands'] if c['name']=='doctests'),readme_examples=next(c['passed'] for c in pre_report['commands'] if c['name']=='readme-examples'),workflow_tests=next(c['passed'] for c in pre_report['commands'] if c['name']=='workflow-fixture'),frozen_downstream_comparisons=checks,independent_feature_configurations=10,previous_operation_families=104,preserved_completion_cases=1835,approved_geometry_operation_families=9,baseline_manifest_sha256=manifest,qualified_current_source_sha256=selected,resource_fraction=0.3,all_passed=True,limitations=['No new real-device GPU execution or GPU performance qualification','Downstream timing ratios are historical diagnostics, not a new performance gate','Prior performance/device reports remain tied to their captured sources'])
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
relative=out.relative_to(root/'crates/staged-math/docs')
readme=f'''# Completed category-review implementation

The 24-category review is implemented on `codex/scalar-preparation-test` from
`1979b5675202f6ddd6f64ea77d4069a0b9e8d374`. The [report](report.json) links exact
source archives, checks, baseline identities and completed resource receipts.

- **483 CPU library/consumer tests** pass; all ten independent feature builds pass.
- **20 scalar-only tests, 95 doctests, four README examples and one f32/f64 Workflow fixture** pass.
- Strict all-feature Clippy and public documentation pass, including CUDA compilation.
- **36 frozen comparisons** pass for OmniFluid, DSES and fandong: f32/f64, one/four workers, two replay traces and one larger final-state comparison each.
- All **104 previous operation families and 1,835 typed completion cases** are preserved. Nine explicit linear-geometry families are added.
- Boundaries, public API/effects and immutable baseline audits pass. No old numerical producer ran.

The full CPU [capture](../../refactor-foundation/{cpu.name}/report.json) includes
sources, per-suite logs and completed-executable cleanup. The downstream
[capture](../../downstream/{downstream.name}/report.json) retains all three
application trees and frozen payload comparisons. Application native interfaces
are unchanged; the local Workflow expression fixture uses the new grammar.

The API inventory counts shared MathematicalOperations methods once on their
trait. Its 212 exports and 2,628 own signatures are a documentation inventory,
not a like-for-like count of concrete numerical overloads; the separate
completion audit preserves those cases. Pending descriptions retain ownership
and arguments without numerical allocation, then use the existing private
execution adapters at final destination selection.

Each run used one OS-enforced job with nine CPU equivalents and 8 GiB RAM,
within the requested 30% limit. Resource receipts are in preflight, postflight
and the CPU capture. Completed disposable executables were removed; frozen
baselines, source archives and numerical results were retained.

Mixed CPU-fallback behavior is tested. Real-device GPU execution and performance
were not rerun in this round. The downstream runner's historical timing ratios
remain diagnostics across different host conditions; earlier performance/device
reports retain their own source scope.
'''
(out/'README.md').write_text(readme)
p=root/'crates/staged-math/docs/READINESS.md';s=p.read_text();start=s.index('[Current qualification]');end=s.index('\nCurrent lifecycle:',start);s=s[:start]+f'''[Current qualification]({relative}/README.md) records the completed 24-category
refactor: 483 CPU tests, ten independent feature configurations, 95 doctests,
20 scalar-only tests, four README examples, the f32/f64 Workflow fixture and
36 exact frozen downstream comparisons. Strict all-feature/CUDA compilation,
module boundaries and public API/effect audits pass under the 30% resource cap.

The operation-first grammar, direct recipe operands and explicit linear geometry
are documented in [the minimal API contract](MINIMAL-API.md) and
[linear geometry](LINEAR-GEOMETRY.md). All previous operation families remain
supported. Earlier numerical, device and performance reports below apply to
their own source captures; this refactor adds no new GPU/performance claim.
''' + s[end:];s=s.replace('[Current lifecycle verification]','[Earlier lifecycle verification]').replace('[Current API migration verification]','[Earlier API migration verification]');p.write_text(s)
p=root/'crates/staged-math/docs/PROGRESS.md';s=p.read_text();s+=f'''\n## Completed category-review refactor (2026-12-07 UTC)\n\nImplemented the final accepted review: operation-first destination-last typed\ncompletion, identity-preserving object/recipe operands and exact-token arrays,\nand explicit finite-dimensional linear geometry. Metric certification, basis\nchanges and adjoints reuse existing matrix/factor providers; indefinite pairings\nremain separate from positive-definite norms. Current guides, examples and the\nWorkflow fixture use the same grammar. Native downstream APIs remain unchanged.\n\n[Qualification]({relative}/README.md): 483 CPU tests, ten independent features,\n95 doctests, 20 scalar-only tests, four README examples, the Workflow fixture\nand 36 exact frozen downstream comparisons pass. All-feature/CUDA static checks,\nboundaries and API/effect audits pass. No frozen baseline was regenerated;\nno new device execution or performance result is claimed.\n''';p.write_text(s)
for name in ['MINIMAL-API.md','API-REVIEW.md']:
 p=root/'crates/staged-math/docs'/name;s=p.read_text();s+=f'\nCompleted implementation and verification: [category-review qualification]({relative}/README.md).\n';p.write_text(s)
state=Path('/tmp/staged-review-implementation-state.json');j=json.loads(state.read_text());j['aggregate_evidence']=str(out);j['active_job']=None;j['completed_checks']['downstream']='36 exact frozen comparisons passed: OmniFluid,DSES,fandong f32/f64 workers1/4';j['completed_checks']['postflight']='Strict all-feature/CUDA clippy/docs and API audits passed on final runtime';j['next']=['Final documentation/format/diff checks; inspect scoped changes and evidence','Commit/push current test branch, verify clean working state and remote alignment'];state.write_text(json.dumps(j,indent=2)+'\n')
print(out)
