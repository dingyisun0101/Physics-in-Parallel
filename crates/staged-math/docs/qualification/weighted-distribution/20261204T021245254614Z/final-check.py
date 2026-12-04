from pathlib import Path
import hashlib,json,subprocess
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
evidence=root/'crates/staged-math/docs/qualification/weighted-distribution/20261204T021245254614Z'
prior=json.loads((evidence/'report.json').read_text())
assert all(c['exit_code']==0 for c in prior['commands'] if c['name']!='diff-check')
assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==expected for name,expected in prior['runtime_and_tutorial_sha256'].items())
commands=[]
for name,args in [('api-check',['python3','tests/staged-math-consumer/audit_public_api.py']),('diff-check',['git','diff','--check'])]:
    result=subprocess.run(args,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (evidence/(name+'-final.log')).write_text(result.stdout)
    commands.append({'name':name,'command':args,'exit_code':result.returncode})
    print(name,'PASS' if result.returncode==0 else 'FAIL',result.stdout.strip(),flush=True)
    if result.returncode: raise SystemExit(result.returncode)
report={'format':'staged-math.weighted-distribution-docs-combined.v1','scope':'All required checks passed; the original final diff check caught a trailing blank line, corrected without changes to code, examples or tutorial',
 'preceding_report':'report.json','whitespace_correction':'whitespace-fix.json','final_commands':commands,'all_passed':True,'runtime_and_tutorial_unchanged':True,
 'resource_limits':json.loads(Path('/tmp/staged-distribution-docs-finish-limits.json').read_text())}
(evidence/'combined-report.json').write_text(json.dumps(report,indent=2)+'\n')
