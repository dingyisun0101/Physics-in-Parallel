"""One fixed-core campaign; read-only frequency/activity evidence never excludes samples."""
from pathlib import Path
import subprocess,json,gzip,os,threading,time,sys,shutil,hashlib
args=sys.argv[1:];mode=args[args.index('--mode')+1];round=args[args.index('--round')+1];r=Path.cwd();base=r/f'crates/staged-math/docs/qualification/performance-rounds/{mode}/round-{round}';before=set(base.glob('*/report.json'));samples=[];stop=threading.Event()
def observe():
 os.sched_setaffinity(0,{8})
 while not stop.is_set():
  freqs={str(c):Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq').read_text().strip() for c in [0,4]};stat=[line for line in Path('/proc/stat').read_text().splitlines() if line.startswith(('cpu0 ','cpu4 '))];samples.append({'monotonic':time.monotonic(),'frequencies_khz':freqs,'cpu_stat':stat});stop.wait(.1)
os.sched_setaffinity(0,{4});thread=threading.Thread(target=observe);thread.start()
try:code=subprocess.call(['python3','/tmp/staged_cuda_performance_round.py',*args])
finally:stop.set();thread.join()
added=set(base.glob('*/report.json'))-before;assert len(added)==1;path=added.pop();v=json.loads(path.read_text());(path.parent/'core-observations.json.gz').write_bytes(gzip.compress(json.dumps(samples).encode(),mtime=0));shutil.copyfile(__file__,path.parent/'measurement-controller.py');v['physical_control_cpu']=4;v['observer_cpu']=8;v['observer_interval_seconds']=.1;v['measurement_controller_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();v['measurement_protocol']='Fresh predeclared complete CPU/mixed three-pair campaign on physical CPU4 after retained CPU0 round3 shared timing transition. Core8 low-rate read-only frequency/activity recording. All nine samples, medians, fixed budgets and misses retained; observations never filter measurements. No system policy or global affinity changes.';path.write_text(json.dumps(v,indent=2)+'\n');sys.exit(code)
