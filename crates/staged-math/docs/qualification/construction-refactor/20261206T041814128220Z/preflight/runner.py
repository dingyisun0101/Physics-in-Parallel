"""Serial Stage-1 checks for shared construction and native API boundaries; no baseline or GPU producer runs."""
from pathlib import Path
import json,os,subprocess,time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
out=Path('/tmp/staged-construction-preflight');out.mkdir(exist_ok=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
cargo=['cargo','+1.97.0'];features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
commands=[
 ('format',cargo+['fmt','-p','staged-math','-p','staged-math-consumer'],{}),
 ('all-feature-library-clippy',cargo+['clippy','--offline','-p','staged-math','--all-features','--all-targets','--','-D','warnings'],{}),
 ('default-native-tests',cargo+['test','--offline','-p','staged-math-consumer','--no-default-features','--test','native'],{}),
 ('all-feature-consumer-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--all-features','--all-targets','--','-D','warnings'],{}),
]
for feature in ['', 'deferred','tensor','cpu','algorithms','sparse','structures','formulations','transforms','random-streams','serde']:
 command=cargo+['clippy','--offline','-p','staged-math','--no-default-features']
 if feature:command+=['--features',feature]
 commands.append(('independent-'+(feature or 'scalar'),command+['--','-D','warnings'],{}))
for suite in ['initializers','in_place_lifecycle','containers','unified_declaration','recipe_grammar','native']:
 commands.append((suite,cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test',suite],{}))
commands.extend([
 ('doctests',cargo+['test','--offline','-p','staged-math','--features',features,'--doc'],{}),
 ('public-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps'],{'RUSTDOCFLAGS':'-Dwarnings'}),
 ('api-generate',['python3','tests/staged-math-consumer/audit_public_api.py','--write'],{}),
 ('api-check',['python3','tests/staged-math-consumer/audit_public_api.py'],{}),
 ('effect-generate',['python3','tests/staged-math-consumer/audit_effects.py','--write'],{}),
 ('effect-check',['python3','tests/staged-math-consumer/audit_effects.py'],{}),
 ('boundaries',['python3','tests/staged-math-consumer/check_boundaries.py'],{}),
])
results=[]
for name,command,extra in commands:
 started=time.monotonic();result=subprocess.run(command,cwd=root,env=env|extra,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (out/(name+'.log')).write_text(result.stdout)
 results.append(dict(name=name,command=command,exit_code=result.returncode,seconds=time.monotonic()-started))
 (out/'report.json').write_text(json.dumps(dict(commands=results,all_passed=len(results)==len(commands) and all(r['exit_code']==0 for r in results)),indent=2)+'\n')
 print(name+': '+('PASS' if result.returncode==0 else 'FAIL'),flush=True)
 if result.returncode:
  print(result.stdout[-16000:],flush=True);raise SystemExit(result.returncode)
