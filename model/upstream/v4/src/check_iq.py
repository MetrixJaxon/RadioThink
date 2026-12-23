"""Shape and dtype validation at the public inference boundary."""
import numpy as np, sys
def verify(task,file):
    a=np.load(file,mmap_mode='r',allow_pickle=False)
    if a.dtype.kind!='f' or a.dtype.itemsize not in (2,4,8):
        raise ValueError('use a floating-point array with I and Q in separate channels')
    shapes={'estimate':(2,1024),'recover':(2,1024),'bulk':(2,1024),'cpu':(2,1024),'v4b':(2,1024),'stream':(4,2,1024)}
    if a.shape[1:]!=shapes[task] or not len(a):
        raise ValueError('expected nonempty [N,%s]'%(','.join(map(str,shapes[task]))))
if __name__=='__main__':verify(sys.argv[1],sys.argv[2])
