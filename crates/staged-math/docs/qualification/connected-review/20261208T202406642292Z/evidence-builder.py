from pathlib import Path
import datetime,gzip,hashlib,json,re,shutil,subprocess,tarfile
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
checks=[]
for directory in ['staged-connected-checks','staged-connected-final-checks','staged-connected-postflight']:
 out=Path('/tmp')/directory
 for check in json.loads((out/'checks.json').read_text()):
  assert check['exit_code']==0,check
  check=dict(check);check['group']=directory;checks.append(check)
final=next(check for check in checks if check['label']=='downstream')
downstream_log=Path('/tmp/staged-connected-final-checks/downstream.log').read_text()
match=re.search(r'(/[^\n]+/crates/staged-math/docs/qualification/downstream/\d+T\d+Z)\s*$',downstream_log);assert match,downstream_log[-500:]
downstream=Path(match[1]);ds=json.loads((downstream/'report.json').read_text());assert ds['all_passed']
assert len(ds['applications'])==3
assert sum(len(app['checks']) for app in ds['applications'].values())==36
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
evidence=root/'crates/staged-math/docs/qualification/connected-review'/stamp;evidence.mkdir(parents=True)
for directory in ['staged-connected-checks','staged-connected-final-checks','staged-connected-postflight']:
 source=Path('/tmp')/directory;destination=evidence/directory;destination.mkdir()
 for path in source.iterdir():
  if path.is_file():
   if path.suffix=='.log':(destination/(path.name+'.gz')).write_bytes(gzip.compress(path.read_bytes(),mtime=0))
   else: shutil.copy2(path,destination/path.name)
for name in ['staged-connected-examples.md','staged-connected-examples.log','staged-connected-examples-command.json','staged-connected-readme.log','staged-connected-readme-command.json','staged-connected-api-review.json','staged-connected-source.json','staged-connected-cleanup.json','staged-connected-examples-initial.md','staged-connected-examples-initial.log','staged-connected-frozen-harness-initial-failure.log','staged-connected-frozen-build-initial-failure.log','staged-connected-postflight.py','staged-connected-checks.py','staged-connected-checks-rest.py','staged-connected-final-checks.py','staged-connected-final-rest.py','staged-connected-execute-examples.py']:
 source=Path('/tmp')/name
 if source.suffix=='.log':(evidence/(source.name+'.gz')).write_bytes(gzip.compress(source.read_bytes(),mtime=0))
 else:shutil.copy2(source,evidence/source.name)
receipts=evidence/'resources';receipts.mkdir()
for path in sorted(Path('/tmp').glob('staged-connected-*-limits.json')):
 record=json.loads(path.read_text());assert record.get('resource_fraction',0.3)<=0.3
 # Finalized receipts alone have measured usage and an exit status.
 if 'usage' in record and 'exit_code' in record:shutil.copy2(path,receipts/path.name)
archives=[]
with tarfile.open(downstream/'pip-sources.tar.gz','r:gz') as archive:
 for item in archive:
  if item.isfile() and (item.name.startswith(('crates/staged-math/src/','crates/staged-compute/src/','vendor/cubecl-cpu/src/')) or item.name in ['Cargo.toml','Cargo.lock']):
   assert (root/item.name).read_bytes()==archive.extractfile(item).read(),item.name
   archives.append(item.name)
def test_counts(path):
 matches=re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored',path.read_text())
 return dict(zip(['passed','failed','ignored'],[sum(int(match[index]) for match in matches) for index in range(3)]))
def consumer_cases(name):
 result=set();suite=''
 for line in Path('/tmp/staged-connected-checks/'+name+'.log').read_text().splitlines():
  match=re.match(r'\s*Running tests/(\w+)\.rs',line)
  if match:suite=match[1]
  match=re.match(r'test (\S+) \.\.\. ok',line)
  if match:result.add((suite,match[1]))
 return result
original=json.loads(Path('/tmp/staged-connected-source.json').read_text())
manifest=root/'tests/migration/baselines/manifest.json'
assert digest(manifest)==original['baseline_manifest_sha256']
counts={name:test_counts(Path('/tmp/staged-connected-checks')/(name+'.log')) for name in ['library','consumer','native-baseline-adapters','scalar-unit','scalar-prelude','scalar-cpu-prelude','scalar-doctests','cpu-doctests','workflow']}
counts['final-cpu-doctests']=test_counts(Path('/tmp/staged-connected-postflight/final-cpu-doctests.log'))
counts['connected-examples']=test_counts(Path('/tmp/staged-connected-examples.log'));counts['readme']=test_counts(Path('/tmp/staged-connected-readme.log'))
unique=counts['library']['passed']+len(consumer_cases('consumer')|consumer_cases('native-baseline-adapters'))
assert unique==495,unique
runtime={name:digest(root/name) for name in archives}
report={'format':'staged-math.connected-review.v1','base_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'scope':'All accepted connected-review feedback, materialized persistence and saved binding consistency','all_final_checks_passed':True,'commands':checks,'test_results':counts,'unique_cpu_library_and_consumer_tests':unique,'preserved_completion_cases':1835,'operation_families':113,'downstream_exact_comparisons':36,'downstream_report':str((downstream/'report.json').relative_to(root)),'downstream_source_archive':str((downstream/'pip-sources.tar.gz').relative_to(root)),'checked_runtime_files_match_archive':len(archives),'runtime_source_sha256':runtime,'baseline_manifest_before':original['baseline_manifest_sha256'],'baseline_manifest_after':digest(manifest),'public_api_catalog_sha256':digest(root/'tests/staged-math-consumer/public_api_catalog.json'),'public_effect_catalog_sha256':digest(root/'tests/staged-math-consumer/public_effect_catalog.json'),'resource_policy':{'maximum_fraction':0.3,'one_heavy_job_at_a_time':True,'cpu_equivalents':9,'memory_limit_bytes':8589934592},'limitations':['CUDA-enabled consumer compilation and public docs passed; real-device execution and performance were not rerun.','The connected mixed-mode example used the CPU-only feature build and CPU fallback.','Downstream historical timing ratios are diagnostics across host conditions, not a new performance gate.'],'corrected_checks':['A compound shared-State test must include the coefficient object.','Norm inference made two Real imports redundant; removed.','Fixed an Error annotation outside a feature-gated doctest block and a missing random namespace import.','Corrected connected example 3 to test overflow before claiming the live graph.','Corrected connected example 5 to translate via explicit constant-tensor addition.','Replaced an attempted legacy frozen harness with the existing staged-candidate harness, which owns workspace isolation and approved dependency accounting.']}
(evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n')
review=json.loads(Path('/tmp/staged-api-combined-review-current.json').read_text())
review['status']='All twelve accepted examples implemented and executed; full feedback refactor qualified.'
review['implementation'].update({'status':'Complete','qualification':str((evidence/'report.json').relative_to(root)),'active_job':None,'verification':{'unique_cpu_tests':495,'connected_examples':12,'frozen_downstream_comparisons':36}})
for decision in review['decisions']:decision['implementation_status']='Implemented and qualified'
for example in review['examples']:example['implemented_verification']='Executed in the updated twelve-example artifact; original reviewed source retained verbatim.'
(evidence/'review-record.json').write_text(json.dumps(review,indent=2)+'\n');Path('/tmp/staged-api-combined-review-current.json').write_text(json.dumps(review,indent=2)+'\n')
(evidence/'README.md').write_text(f"""# Connected-review feedback refactor

All accepted feedback is implemented on the existing test branch. The [report](report.json) records exact commands, source hashes, corrected-check history and completed resource receipts. The [review record](review-record.json) preserves user comments and the accepted examples; [executed examples](staged-connected-examples.md) show the final grammar.

- **495 unique CPU library/consumer tests** pass, including preserved PiP RNG/spatial comparisons.
- **20 scalar-only unit tests**, default and CPU scalar preludes, **43 default / 98 CPU doctests**, **12 connected examples**, **five README examples**, and the **f32/f64 Workflow fixture** pass.
- All ten independent feature configurations, strict all-target/CUDA-enabled compilation, public docs, API/effect inventories and layer boundaries pass.
- All **1,835 existing typed completion cases** remain; **113 operation families** include the nine earlier geometry additions. Seven intrinsic Real result families forward to their existing numerical routes.
- **36 exact frozen downstream comparisons** pass for OmniFluid, DSES and fandong, in f32/f64 with one/four workers. The [downstream capture](../../downstream/{downstream.name}/report.json) retains candidate sources and numerical payloads. Baseline assets remain unchanged; no old producer was rebuilt.

Each heavy job ran alone under nine CPU equivalents and 8 GiB RAM, within 30% of this system. Completed test executables and the failed disposable workspace snapshot were removed; evidence and dependency archives were retained. Qualification iterations include corrected fixture/documentation errors and one legacy harness workspace failure, disclosed in the report and logs.

Real-device GPU execution and performance were not rerun. The mixed example uses the CPU feature build and fallback. Earlier device/performance reports apply to their captured revisions; historical downstream timing ratios are diagnostic.
""")
Path('/tmp/staged-connected-evidence.json').write_text(json.dumps({'directory':str(evidence),'downstream':str(downstream)},indent=2)+'\n')
print(evidence)
