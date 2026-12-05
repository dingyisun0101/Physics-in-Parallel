"""Run one command in a verified private MPS partition; never run it uncapped."""
from pathlib import Path
import argparse,ctypes,json,os,subprocess,sys,tempfile,time,shutil,hashlib

def probe():
 lib=ctypes.CDLL('libcuda.so.1')
 def call(name,*args):
  code=getattr(lib,name)(*args)
  if code: raise RuntimeError(f'{name}: CUDA error {code}')
 call('cuInit',0);device=ctypes.c_int();call('cuDeviceGet',ctypes.byref(device),0)
 context=ctypes.c_void_p();call('cuDevicePrimaryCtxRetain',ctypes.byref(context),device);call('cuCtxSetCurrent',context)
 count=ctypes.c_int();call('cuDeviceGetAttribute',ctypes.byref(count),16,device)
 free=ctypes.c_size_t();total=ctypes.c_size_t();call('cuMemGetInfo_v2',ctypes.byref(free),ctypes.byref(total))
 print(json.dumps({'multiprocessors':count.value,'visible_memory_bytes':total.value,'free_memory_bytes':free.value}),flush=True)
 call('cuDevicePrimaryCtxRelease_v2',device)

if '--probe' in sys.argv:
 probe();sys.exit(0)
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--record',type=Path,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args();command=a.command[1:] if a.command[:1]==['--'] else a.command
record={'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'format':'staged.verified-gpu-partition.v1','command':command,'max_active_thread_percentage':30,'max_device_memory_bytes':6*2**30,'started':time.time(),'executed':False,'all_passed':False}
a.record.parent.mkdir(parents=True,exist_ok=True)
def save():a.record.write_text(json.dumps(record,indent=2)+'\n')
env=os.environ.copy();original=dict(env)
root=Path(tempfile.mkdtemp(prefix='staged-gpu-mps-',dir='/tmp'));(root/'pipes').mkdir();(root/'logs').mkdir()
record['private_control_directory']=str(root)
control=shutil.which('nvidia-cuda-mps-control')
if not control: raise RuntimeError('MPS control unavailable; refusing uncapped device work')
active=subprocess.run(['pgrep','-f',r'(^|/)(nvidia-cuda-mps-(control|server))( |$)'],stdout=subprocess.PIPE,text=True)
if active.returncode not in (0,1):raise RuntimeError('Cannot verify existing MPS controllers; refusing uncapped device work')
if active.returncode==0:raise RuntimeError('An existing MPS controller is active; refusing to change its settings')
started=False
try:
 inventory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines();assert len(inventory)==1
 uuid,name,driver,memory=[s.strip() for s in inventory[0].split(',')];record['hardware']={'uuid':uuid,'name':name,'driver':driver,'memory_bytes':int(memory)*2**20}
 assert record['max_device_memory_bytes']<=0.30*record['hardware']['memory_bytes']
 record['unpartitioned_probe']=json.loads(subprocess.check_output([sys.executable,__file__,'--probe'],env=original,text=True))
 env.update(CUDA_VISIBLE_DEVICES=uuid,CUDA_MPS_PIPE_DIRECTORY=str(root/'pipes'),CUDA_MPS_LOG_DIRECTORY=str(root/'logs'),CUDA_MPS_ACTIVE_THREAD_PERCENTAGE='30',CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=6144M')
 subprocess.run([control,'-d'],env=env,check=True);started=True
 def query(text):
  result=subprocess.run([control],input=text+'\n',env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  record.setdefault('control',[]).append({'request':text,'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr});save()
  if result.returncode:raise RuntimeError('MPS control rejected '+text)
  return result.stdout.strip()
 query('set_default_active_thread_percentage 30');query('set_default_device_pinned_mem_limit 0 6G')
 record['partitioned_probe']=json.loads(subprocess.check_output([sys.executable,__file__,'--probe'],env=env,text=True))
 actual=record['partitioned_probe']['multiprocessors'];available=record['unpartitioned_probe']['multiprocessors'];record['observed_multiprocessor_fraction']=actual/available
 if not 0<actual<=available*0.30:raise RuntimeError('CUDA context does not report an enforced <=30% partition; refusing device work')
 servers=query('get_server_list').split();assert servers
 for server in servers:
  percentage=query('get_active_thread_percentage '+server);memory_limit=query('get_device_pinned_mem_limit '+server+' 0')
  if float(percentage)>30:raise RuntimeError('MPS server percentage exceeds authorized limit')
  import re
  matched=re.fullmatch(r'([0-9.]+)([GMK]?)',memory_limit)
  if not matched:raise RuntimeError('Unrecognized MPS memory limit: '+memory_limit)
  memory_bytes=float(matched[1])*{'':1,'K':2**10,'M':2**20,'G':2**30}[matched[2]]
  if not 0<memory_bytes<=record['max_device_memory_bytes']:raise RuntimeError('MPS device-memory limit exceeds authorized partition')
 record['partition_verified']=True;save();print(json.dumps({'gpu_partition_verified':True,'multiprocessors':actual,'total_multiprocessors':available,'memory_limit_bytes':record['max_device_memory_bytes']}),flush=True)
 if command:
  record['executed']=True;save();result=subprocess.run(command,env=env);record['exit_code']=result.returncode
 else:record['exit_code']=0
 record['all_passed']=record['exit_code']==0
except Exception as error:
 record['error']=str(error);record['exit_code']=1
finally:
 if started:
  result=subprocess.run([control],input='quit\n',env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);record['shutdown']={'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
 record['finished']=time.time();save()
 # Preserve logs beside the evidence; only the closed private pipe directory is disposable.
 shutil.copytree(root/'logs',a.record.with_suffix('.mps-logs'),dirs_exist_ok=True)
 if record.get('shutdown',{}).get('exit_code')==0:shutil.rmtree(root)
if not record['all_passed']:print(json.dumps({'gpu_partition_failed':record.get('error'),'record':str(a.record)}),flush=True)
sys.exit(record['exit_code'])
