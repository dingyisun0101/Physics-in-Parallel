from pathlib import Path
import subprocess, json, time, gzip
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
out=Path('/tmp/staged-connected-checks')
out.mkdir(exist_ok=True)
cargo=['cargo','+1.97.0']
features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
commands=[('format',cargo+['fmt','--all']),('consumer-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--all-features','--all-targets','--','-D','warnings'])]
for feature in ['', 'deferred','tensor','sparse','algorithms','structures','formulations','transforms','random-streams','serde']:
    command=cargo+['clippy','--offline','-p','staged-math','--no-default-features']
    if feature: command+=['--features',feature]
    commands.append(('independent-'+(feature or 'scalar'),command+['--','-D','warnings']))
commands += [('library',cargo+['test','--offline','-p','staged-math','--features',features,'--lib','--','--test-threads=1']),('consumer',cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--tests','--','--test-threads=1']),('scalar-prelude',cargo+['test','--offline','-p','staged-math-consumer','--no-default-features','--test','prelude','--','--test-threads=1']),('scalar-cpu-prelude',cargo+['test','--offline','-p','staged-math-consumer','--no-default-features','--features','scalar-cpu','--test','prelude','--','--test-threads=1']),('scalar-doctests',cargo+['test','--offline','-p','staged-math','--no-default-features','--doc']),('cpu-doctests',cargo+['test','--offline','-p','staged-math','--features',features,'--doc','--','--test-threads=1']),('workflow',cargo+['test','--offline','-p','staged-consumer','--features','math-workflow','--test','workflow','mathematical_definitions_run_in_workflow_with_fixed_precision_and_no_host_state_mirror','--','--exact']),('public-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps'])]
previous=json.loads((out/'checks.json').read_text())
successful={item['label'] for item in previous if item['exit_code']==0}
commands=[(label,command) for label,command in commands if label not in successful]
commands += [('scalar-unit',cargo+['test','--offline','-p','staged-math','--no-default-features','--lib','--','--test-threads=1']),('native-baseline-adapters',cargo+['test','--offline','-p','staged-math-consumer','--features',features+',performance','--test','random_streams','--test','sampling_orders','--test','scientific_tools','--test','spatial','--','--test-threads=1'])]
results=[item for item in previous if item['exit_code']==0]

for label, command in commands:
    print('START',label,flush=True)
    start=time.monotonic()
    with (out/(label+'.log')).open('w') as log:
        result=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
    item={'label':label,'command':command,'exit_code':result.returncode,'elapsed_seconds':time.monotonic()-start}
    results.append(item)
    (out/'checks.json').write_text(json.dumps(results,indent=2)+'\n')
    print('END',label,result.returncode,round(item['elapsed_seconds'],2),flush=True)
    if result.returncode:
        print((out/(label+'.log')).read_text()[-16000:],flush=True)
        raise SystemExit(result.returncode)
