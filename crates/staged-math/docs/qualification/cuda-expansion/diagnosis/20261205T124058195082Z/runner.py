from pathlib import Path
import subprocess,json,gzip,datetime,shutil,hashlib
r=Path.cwd();out=r/'crates/staged-math/docs/qualification/cuda-expansion/diagnosis'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);commands=[]
for cpu in [0,4]:
 if cpu==0:
  x=subprocess.run(['rustc','+1.97.0','--edition=2024','-C','opt-level=3','-C','lto=fat','-C','codegen-units=1','/tmp/staged-solve-kernels/probe.rs','-o','/tmp/staged-solve-kernels/probe'],capture_output=True,text=True);commands.append({'name':'build','exit_code':x.returncode});(out/'build.log.gz').write_bytes(gzip.compress((x.stdout+x.stderr).encode(),mtime=0));assert x.returncode==0,x.stderr
 x=subprocess.run(['taskset','-c',str(cpu),'/tmp/staged-solve-kernels/probe'],capture_output=True,text=True);(out/f'cpu-{cpu}.log.gz').write_bytes(gzip.compress((x.stdout+x.stderr).encode(),mtime=0));commands.append({'name':f'cpu-{cpu}','exit_code':x.returncode});assert x.returncode==0,x.stderr;print('CPU',cpu,x.stdout,flush=True)
(out/'report.json').write_text(json.dumps({'scope':'Controlled raw f64 sparse-to-column-major packing and full/lower-triangle finite checks, same buffers, 9 alternating samples, all lower exceptional positions, CPUs0/4. No production change or acceptance-threshold change.','commands':commands,'all_passed':all(x['exit_code']==0 for x in commands)},indent=2)+'\n');shutil.copyfile('/tmp/staged-solve-kernels/probe.rs',out/'probe.rs');shutil.copyfile(__file__,out/'runner.py');Path('/tmp/staged-solve-kernels-path.txt').write_text(str(out));print(out,flush=True)
