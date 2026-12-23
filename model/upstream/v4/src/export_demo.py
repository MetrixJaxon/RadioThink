"""Small physical traces for the offline report and executable numerical test vectors.
No placeholder waveforms. Every index maps to an actual panel row.
"""
from pathlib import Path
import json, numpy as np
from physics import pwelch,as_complex
from frequency import recover
R=Path(__file__).resolve().parents[1]
D=R/'demo'
D.mkdir(exist_ok=True)
def psd(iq):
    v=np.fft.fftshift(pwelch(as_complex(iq)),axes=1)
    # Average pairs of adjacent frequency bins before converting to dB.
    v=10*np.log10(np.maximum(v.reshape(len(iq),128,2).mean(2),1.e-10))
    return np.rint((v-v.max(1,keepdims=True)).clip(-72,0)).astype(int).tolist()
def phase(iq,ref):
    v=as_complex(iq);r=as_complex(ref)
    c=(v*r.conj()).reshape(len(r),16,64).sum(2)
    u=np.angle(c*np.conj(c[:,:1]),deg=True)
    return np.rint(u).astype(int).tolist()
def examples():
    x=np.load(R/'stage/iq/sim_dev.npy',mmap_mode='r')[:12]
    y=np.load(R/'stage/t4/dev_input.npz')['iq'][:12]
    np.save(D/'iq_single.npy',x[:,0]);np.save(D/'iq_contiguous.npy',x)
    np.save(D/'iq_wide.npy',y)
    print('12 synthetic development examples per task')
def main():
    examples()
    x=np.load(R/'stage/iq/b210.npy',mmap_mode='r')[:,0]
    a=np.load(R/'stage/t4/b210_input.npz')['iq'];ref=np.load(R/'stage/t4/b210_targets.npz')['ref']
    p=R/'artifacts/predictions'
    v3=np.load(p/'t4_raw_b210.npz')
    v4=np.load(p/'guard_t4_b210.npz')
    old=recover(a,v3['raw_first'][:,9],v3['raw_second'][:,1])
    new=recover(a,v4['fc'],v4['bw'])
    data={'t3':psd(x),'t4':psd(a),'v3phase':phase(old,ref),'v4phase':phase(new,ref)}
    with (D/'evidence.json').open('w') as h:json.dump(data,h,separators=(',',':'))
    print('B210 PSDs',len(data['t3']),len(data['t4']))
if __name__=='__main__':main()
