from pathlib import Path
import subprocess,json,gzip,datetime,os,hashlib,shutil,threading,time
r=Path.cwd();out=r/'crates/staged-math/docs/qualification/cuda-expansion/diagnosis'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);env=os.environ.copy();env.update(STAGED_BENCHMARK_MODE='cpu',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');binary=r/'target/staged-build/release/examples/general_operation_performance';runs=[]
print('Evidence:',out,flush=True)
for number,cpu in enumerate([0,4,4,0,0,4],1):
 samples=[];stop=threading.Event()
 def observe():
  os.sched_setaffinity(0,{8})
  while not stop.is_set():
   freqs={str(c):Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq').read_text().strip() for c in [0,4]}
   stat=[line for line in Path('/proc/stat').read_text().splitlines() if line.startswith(('cpu0 ','cpu4 '))];samples.append({'monotonic':time.monotonic(),'frequencies_khz':freqs,'cpu_stat':stat});stop.wait(.05)
 thread=threading.Thread(target=observe);thread.start();cmd=['taskset','-c',str(cpu),str(binary)];p=subprocess.Popen(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);lines=[];rows=[]
 for line in p.stdout:
  lines.append(line)
  if line.startswith('{'):rows.append({'observed_at':time.monotonic(),'measurement':json.loads(line)})
 stderr=p.stderr.read();code=p.wait();stop.set();thread.join();(out/f'run-{number}.stdout.gz').write_bytes(gzip.compress(''.join(lines).encode(),mtime=0));(out/f'run-{number}.stderr.gz').write_bytes(gzip.compress(stderr.encode(),mtime=0));(out/f'run-{number}.observations.json.gz').write_bytes(gzip.compress(json.dumps(samples).encode(),mtime=0));misses=[v['measurement'] for v in rows if not v['measurement']['budget_pass']];runs.append({'run':number,'physical_cpu':cpu,'command':cmd,'exit_code':code,'cases':rows,'budget_misses':misses});print('CONTROL',number,'core',cpu,'cases',len(rows),'misses',[(v['operation'],v['representation'],v['size'],round(v['staged_ns']-(1.25*v['reference_ns']+1000),2)) for v in misses],flush=True);assert code==0 and len(rows)==90
v={'scope':'Six predeclared complete unchanged-executable general-family CPU controls, balanced core order0/4/4/0/0/4 after CPU round3 timing transition. Core8 low-rate read-only observer records native frequency and CPU time counters. Every sample and miss is retained; no governor/affinity outside these child jobs or system policy is changed. These are diagnostics, not complete rounds.','binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'runs':runs,'all_executed':all(x['exit_code']==0 for x in runs),'all_passed':not any(x['budget_misses'] for x in runs)};(out/'report.json').write_text(json.dumps(v,indent=2)+'\n');shutil.copyfile(__file__,out/'runner.py');Path('/tmp/staged-core-transition-path.txt').write_text(str(out));print(out,flush=True)
