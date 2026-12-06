"""Serial declaration migration preflight; numerical baselines are not produced."""
from pathlib import Path
import json,os,subprocess,time
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
out=Path('/tmp/staged-recipe-preflight');out.mkdir(exist_ok=True)
env=os.environ.copy();env.update(CARGO_HOME=str(root/'target/staged-cargo-home'),CARGO_TARGET_DIR=str(root/'target/staged-build'))
cargo=['cargo','+1.97.0'];features='cpu,sparse,serde,structures,algorithms,formulations,random-streams,transforms'
commands=[
 ('format',cargo+['fmt','-p','staged-math','-p','staged-math-consumer'],{}),
 ('all-features-clippy',cargo+['clippy','--offline','-p','staged-math','--all-features','--all-targets','--','-D','warnings'],{}),
 ('consumer-clippy',cargo+['clippy','--offline','-p','staged-math-consumer','--features',features+',performance','--all-targets','--','-D','warnings'],{}),
 ('containers',cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test','containers'],{}),
 ('recipe-grammar',cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test','recipe_grammar'],{}),
 ('unified-declaration',cargo+['test','--offline','-p','staged-math-consumer','--features',features,'--test','unified_declaration'],{}),
 ('doctests',cargo+['test','--offline','-p','staged-math','--features',features,'--doc'],{}),
 ('public-docs',cargo+['doc','--offline','-p','staged-math','--all-features','--no-deps'],{'RUSTDOCFLAGS':'-Dwarnings'}),
 ('api-generate',['python3','tests/staged-math-consumer/audit_public_api.py','--write'],{}),
 ('api-check',['python3','tests/staged-math-consumer/audit_public_api.py'],{}),
 ('api-reduction',['python3','tests/staged-math-consumer/review_api_reduction.py','--output',str(out/'api-surface.json')],{}),
]
results=[]
for name,command,extra in commands:
 start=time.monotonic();result=subprocess.run(command,cwd=root,env=env|extra,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (out/(name+'.log')).write_text(result.stdout)
 results.append({'name':name,'command':command,'exit_code':result.returncode,'seconds':time.monotonic()-start})
 (out/'report.json').write_text(json.dumps({'commands':results,'all_passed':len(results)==len(commands) and all(r['exit_code']==0 for r in results)},indent=2)+'\n')
 print(name+': '+('PASS' if result.returncode==0 else 'FAIL'),flush=True)
 if result.returncode:
  print(result.stdout[-16000:],flush=True);raise SystemExit(result.returncode)
