"""Source-qualified sequential CPU/mixed performance round; retains every sample and miss."""
from pathlib import Path
import argparse,datetime,gzip,hashlib,json,os,statistics,subprocess,sys,tarfile,time
p=argparse.ArgumentParser();p.add_argument('--round',type=int,choices=[1,2,3],required=True);p.add_argument('--mode',choices=['cpu','mixed'],required=True);p.add_argument('--resource-record',type=Path,required=True);p.add_argument('--first-family-only',action='store_true');args=p.parse_args()
root=Path.cwd();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out=root/'crates/staged-math/docs/qualification/performance-rounds'/args.mode/f'round-{args.round}'/stamp;out.mkdir(parents=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'),STAGED_BENCHMARK_MODE=args.mode,RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
# Complete-call budgets are fixed before measurement. Native scalar uses the existing zero-cost gate.
families=[('native_operation_performance',None),('broad_operation_performance',None),('scientific_tool_performance','scientific_tool_ledger.json'),('structured_performance','structured_ledger.json'),('inner_product_performance','inner_product_ledger.json'),('compact_reduction_performance','compact_reduction_ledger.json'),('packed_performance','packed_ledger.json'),('object_collection_performance',None),('native_performance',None),('tensor_layout_performance',None),('general_operation_performance',None)]
if args.mode=='mixed':families.append(('gpu_performance',None))
if args.first_family_only:families=families[:2]
paths=[root/'Cargo.toml',root/'Cargo.lock']
for folder in ['crates/staged-math','crates/staged-compute','vendor/cubecl-cpu','tests/staged-math-consumer']:
 paths.extend(q for q in (root/folder).rglob('*') if q.is_file() and 'qualification' not in q.parts and '__pycache__' not in q.parts)
paths=sorted(set(paths));hashes={str(q.relative_to(root)):hashlib.sha256(q.read_bytes()).hexdigest() for q in paths}
with tarfile.open(out/'sources.tar.gz','w:gz') as archive:
 for q in paths:archive.add(q,arcname=str(q.relative_to(root)))
manifest=root/'tests/migration/baselines/manifest.json';baseline=hashlib.sha256(manifest.read_bytes()).hexdigest()
report={'format':'staged.performance-round.v1','round':args.round,'mode':args.mode,'families':[name for name,_ in families],'partial_family_selection':args.first_family_only,'source_sha256':hashes,'baseline_before':baseline,'cases':[],'commands':[],'all_passed':False,'all_families_completed':False,'complete_call_budget':{'relative':1.25,'absolute_ns':1000},'native_scalar_budget':{'relative':1.10,'absolute_ns':0.5},'resource_record':str(args.resource_record)}
def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print('Evidence:',out,flush=True);save()
def run(name,command):
 start=time.monotonic();r=subprocess.run(command,cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);(out/(name+'.stdout.gz')).write_bytes(gzip.compress(r.stdout.encode(),mtime=0));(out/(name+'.stderr.gz')).write_bytes(gzip.compress(r.stderr.encode(),mtime=0));report['commands'].append({'name':name,'command':command,'exit_code':r.returncode,'seconds':time.monotonic()-start});save()
 if r.returncode:print(name,'FAIL',r.stdout[-2000:],r.stderr[-14000:],flush=True);raise SystemExit(r.returncode)
 print(name,'PASS',round(time.monotonic()-start,2),'s',flush=True);return r.stdout
build=['cargo','+1.97.0','build','--release','--offline','-j1','-p','staged-math-consumer','--all-features']
for name,_ in families:build+=['--example',name]
run('build',build)
cpu=min(os.sched_getaffinity(0))
for name,ledger in families:
 command=['taskset','-c',str(cpu),str(root/'target/staged-build/release/examples'/name)]
 if ledger:command.append(str(root/'tests/staged-math-consumer'/ledger))
 raw=run(name,command)
 rows=[json.loads(line) for line in raw.splitlines() if line.startswith('{')]
 assert rows,(name,'no measured cases')
 for row in rows:
  if 'profiles' in row:
   for profile in row['profiles']:
    samples=profile['samples'];variants={variant:statistics.median([s['measurement']['ns_per_operation'] for s in samples if s['variant']==variant]) for variant in {s['variant'] for s in samples}}
    candidates=[variant for variant in ['staged','staged_new','staged_supplied','staged_initialize','staged_clone'] if variant in variants]
    references=[variant for variant in ['pip','vec','vec_checked','vec_unchecked','pip_initialize'] if variant in variants]
    if name=='inner_product_performance':references=['vec_unchecked','pip']
    for candidate in candidates:
     matched_references=references
     if candidate=='staged_initialize':matched_references=[ref for ref in ['pip_initialize','vec_initialize'] if ref in variants]
     if candidate=='staged_clone':matched_references=[ref for ref in ['pip_clone','vec_clone'] if ref in variants]
     comparisons={reference:{'ratio':variants[candidate]/variants[reference],'passed':variants[candidate]<=1.25*variants[reference]+1000} for reference in matched_references}
     assert comparisons,(name,candidate,'no matched reference')
     report['cases'].append({'family':name,'identity':{**{key:profile[key] for key in ['representation','entries','operation','source_fixture'] if key in profile},'destination':candidate},'median_ns':variants,'comparisons':comparisons,'passed':all(c['passed'] for c in comparisons.values())})
  else:
   passed=all(value for key,value in row.items() if (key.endswith('_pass') or key in ['within_declared_budget','facade_budget_pass']) and isinstance(value,bool))
   report['cases'].append({'family':name,'identity':{key:row[key] for key in ['operation','representation','size','length','steps','storage','destination'] if key in row},'passed':passed,'measurement':row})
 save()
 failures=[case for case in report['cases'] if case['family']==name and not case['passed']];print(name,'cases',sum(case['family']==name for case in report['cases']),'budget misses',len(failures),flush=True)
report['source_unchanged_during_run']=all(hashlib.sha256((root/path).read_bytes()).hexdigest()==sha for path,sha in hashes.items());report['baseline_after']=hashlib.sha256(manifest.read_bytes()).hexdigest();report['all_families_completed']=True;report['all_passed']=report['source_unchanged_during_run'] and report['baseline_after']==baseline and all(case['passed'] for case in report['cases']);report['budget_misses']=[case for case in report['cases'] if not case['passed']];save();(out/'runner.py').write_text(Path(__file__).read_text());print(json.dumps({'report':str(out/'report.json'),'cases':len(report['cases']),'budget_misses':len(report['budget_misses']),'all_passed':report['all_passed']}),flush=True)
# Round 1 deliberately retains misses for the optimization round, without discarding other families.
sys.exit(0 if report['all_families_completed'] and report['source_unchanged_during_run'] else 1)
