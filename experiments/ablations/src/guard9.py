"""Check that CUDA sees exactly the preselected device before importing the training program."""
import ctypes as c,os,sys,runpy
from pathlib import Path
name=Path(sys.argv[1])
assert name.parent==Path("src") and name.suffix=='.py'
import torch
torch.cuda.set_device(0)
assert torch.cuda.device_count()==1
d=c.c_int()
cuda=c.CDLL("libcuda.so.1")
assert cuda.cuDeviceGet(c.byref(d),0)==0
bus=c.create_string_buffer(32)
assert cuda.cuDeviceGetPCIBusId(bus,32,d)==0
assert bus.value.decode().upper().endswith(':'+os.environ['RT_PCI']+':00.0')
free,capacity=torch.cuda.mem_get_info()
if free<capacity*.96:raise SystemExit(11)
x=torch.arange(16,device="cuda",dtype=torch.float32).reshape(4,4)
assert torch.equal((x @ x.T).cpu(),x.cpu() @ x.T.cpu())
torch.cuda.synchronize()
print("GPU guard OK",torch.cuda.get_device_name(),bus.value,free//2**20,flush=True)
del x
torch.cuda.empty_cache()
sys.argv=sys.argv[1:]
runpy.run_path(str(name),run_name='__main__')
