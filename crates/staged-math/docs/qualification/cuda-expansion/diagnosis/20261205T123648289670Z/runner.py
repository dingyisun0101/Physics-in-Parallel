"""Predeclared unchanged-binary controls; timing misses remain evidence, not discarded samples."""
from pathlib import Path
import os,json,time,subprocess,select,datetime,gzip,hashlib,shutil
r=Path.cwd();out=r/'crates/staged-math/docs/qualification/cuda-expansion/diagnosis'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);binary=r/'target/staged-build/release/examples/broad_operation_performance';env=os.environ.copy();env.update(STAGED_BENCHMARK_MODE='mixed',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');sdk=json.loads((r/'target/cuda-libraries/runtime-manifest.json').read_text());env['LD_LIBRARY_PATH']=':'.join(sdk['library_directories']);allowed=os.sched_getaffinity(0);assert {0,4,8}<=allowed;os.sched_setaffinity(0,{8});runs=[]
print('Evidence:',out,flush=True)
for cpu in [0,4]:
 command=['taskset','-c',str(cpu),str(binary)];stderr=(out/f'cpu-{cpu}.stderr').open('w');p=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=stderr,text=False,bufsize=0);buffer=b'';lines=[];frames=[];start=time.monotonic();previous=start;last_sched=[0,0,0];window=[];rows=[]
 while True:
  now=time.monotonic()
  try:
   sched=[int(x) for x in Path(f'/proc/{p.pid}/schedstat').read_text().split()];frequency=int(Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq').read_text());frame={'elapsed_seconds':now-start,'runtime_ns':sched[0],'wait_ns':sched[1],'slices':sched[2],'frequency_khz':frequency};frames.append(frame);window.append(frame)
  except (FileNotFoundError,ProcessLookupError):pass
  ready,_,_=select.select([p.stdout],[],[],0.01)
  if ready:
   data=os.read(p.stdout.fileno(),65536)
   if not data:break
   buffer+=data
   while b'\n' in buffer:
    line,buffer=buffer.split(b'\n',1);lines.append(line.decode())
    if line.startswith(b'{'):
     row=json.loads(line);last=window[-1] if window else {'runtime_ns':last_sched[0],'wait_ns':last_sched[1],'slices':last_sched[2]};row['diagnostic_interval']={'wall_ns':int((time.monotonic()-previous)*1e9),'runtime_ns':last['runtime_ns']-last_sched[0],'runnable_wait_ns':last['wait_ns']-last_sched[1],'slices':last['slices']-last_sched[2],'frequency_min_khz':min((x['frequency_khz'] for x in window),default=None),'frequency_max_khz':max((x['frequency_khz'] for x in window),default=None)};previous=time.monotonic();last_sched=[last[k] for k in ['runtime_ns','wait_ns','slices']];window=[];rows.append(row)
 code=p.wait();stderr.close();(out/f'cpu-{cpu}.stdout.gz').write_bytes(gzip.compress(('\n'.join(lines)+'\n').encode(),mtime=0));(out/f'cpu-{cpu}.monitor.json.gz').write_bytes(gzip.compress(json.dumps(frames).encode(),mtime=0));misses=[x for x in rows if not x['budget_pass']];runs.append({'cpu':cpu,'command':command,'exit_code':code,'cases':rows,'budget_misses':misses,'duration_seconds':time.monotonic()-start});print('CONTROL',cpu,'cases',len(rows),'misses',[(x['operation'],x['representation'],x['size'],x['storage']) for x in misses],flush=True)
 assert code==0 and len(rows)==507
v={'scope':'Two predeclared unchanged complete broad-family diagnostic processes on allowed physical P-cores 0 and 4; same binary, GPU environment, data, samples and thresholds. Monitor pinned to CPU8. Per-case scheduler and observed frequency intervals include setup/printing; frequency is an observation, not a cause attribution. Misses remain retained. Not a final performance round.','binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'runs':runs,'all_passed':all(x['exit_code']==0 for x in runs)};(out/'report.json').write_text(json.dumps(v,indent=2)+'\n');shutil.copyfile(__file__,out/'runner.py');Path('/tmp/staged-solve-scheduling-path.txt').write_text(str(out));print(out,flush=True)
