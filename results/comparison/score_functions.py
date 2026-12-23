"""Pure evaluation functions from the project signal, scoring and text-parsing modules."""
import numpy as np, json,re,math
from scipy import signal
from typing import Tuple,Dict
TINY=1.e-12
SCALE=np.array([0.050468795001506805, 4.81350040435791, 0.23325100541114807, 0.0005273700808174908],dtype='f4')

def hcut(cut):return signal.firwin(129,cutoff=cut,window=('kaiser',5.653),fs=1.)

def recover(x,fc,bw):
    freq=np.asarray(fc)
    z=(x[:,0].astype(float)+1j*x[:,1].astype(float))*np.exp(-2j*np.pi*freq[:,None]*np.arange(1024))
    cut=[round(float(np.clip(.62*b,.03,.45))*200)/200 for b in bw]
    h=np.stack([hcut(b) for b in cut])
    u=signal.fftconvolve(np.pad(z,((0,0),(64,64)),mode='reflect'),h,mode='valid',axes=1)
    u/=np.maximum(np.sqrt(np.mean(abs(u)**2,axis=1,keepdims=True)),TINY)
    return np.stack([u.real,u.imag],axis=1).astype('f4')

def rho(y,z,block):
    def cx(a):return a[:,0].astype(float)+1j*a[:,1].astype(float)
    a=cx(y);b=cx(z);ab=(a*b.conj()).reshape(len(a),-1,block)
    return abs(ab.sum(2)).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),TINY)

def loss_np(y,p):
    m=np.ones((len(y),4),dtype='f4');m[:,2]=y[:,4];m/=m.sum(1,keepdims=True)
    return (np.abs(y[:,:4]-p)*m/SCALE).sum(1)

def avg(a):
    valid=np.isfinite(a)
    return np.where(valid.sum(0)>0,np.where(valid,a,0.).sum(0)/valid.sum(0).clip(1),np.nan)

def metric3(y,p):
    y=np.asarray(y,dtype='f8');p=np.asarray(p,dtype='f8')
    err=abs(y[:,:4]-p)
    ok=y[:,4]>.5
    err[~ok,2]=np.nan
    return np.column_stack([loss_np(y,p),err,err[:,0]<=.05*y[:,0]])

def metric4(x,ref,fc,bw,fs,p):
    z=recover(x,p[:,0],p[:,1])
    err=abs(p[:,0]-fc)
    return np.column_stack([rho(ref,z,1024),rho(ref,z,64),err,abs(p[:,1]-bw),err*fs/1000. if np.all(fs>0) else np.full(len(x),np.nan)])

def _extract_json(text: str) -> Tuple[Dict, bool]:
    s = text.strip()
    i0, i1 = s.find("{"), s.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            obj = json.loads(s[i0 : i1 + 1])
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass
    return {}, False

def _parse_float(val, default: float, lo: float, hi: float) -> float:
    try:
        x = float(val)
        if math.isfinite(x):
            return float(np.clip(x, lo, hi))
    except Exception:
        pass
    return default

def parse_t3a_response(text: str) -> Tuple[float, float, float, float]:
    js, ok = _extract_json(text)
    sym, snr, rol, cfo = 0.20, 7.5, 0.35, 0.0
    if ok:
        sym = _parse_float(js.get("sym_rate"), sym, 0.0, 0.5)
        snr = _parse_float(js.get("snr_db"), snr, -20.0, 35.0)
        if str(js.get("rolloff", "")).upper() != "NA":
            rol = _parse_float(js.get("rolloff"), rol, 0.0, 1.0)
        cfo = _parse_float(js.get("cfo_fine"), cfo, -0.005, 0.005)
    else:
        m_sym = re.search(r"sym_rate[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_snr = re.search(r"snr(?:_db)?[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_rol = re.search(r"rolloff[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_cfo = re.search(r"cfo(?:_fine)?[\"']?\s*[:=]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)", text, re.I)
        if m_sym:
            sym = _parse_float(m_sym.group(1), sym, 0.0, 0.5)
        if m_snr:
            snr = _parse_float(m_snr.group(1), snr, -20.0, 35.0)
        if m_rol:
            rol = _parse_float(m_rol.group(1), rol, 0.0, 1.0)
        if m_cfo:
            cfo = _parse_float(m_cfo.group(1), cfo, -0.005, 0.005)
    return sym, snr, rol, cfo

def parse_t3b_response(text: str) -> Tuple[float, float]:
    js, ok = _extract_json(text)
    fc, bw = 0.0, 0.20
    if ok:
        fc = _parse_float(js.get("fc_norm"), fc, -0.25, 0.25)
        bw = _parse_float(js.get("bw_norm"), bw, 0.03, 0.46)
    else:
        m_fc = re.search(r"fc_norm[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_bw = re.search(r"bw_norm[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        if m_fc:
            fc = _parse_float(m_fc.group(1), fc, -0.25, 0.25)
        if m_bw:
            bw = _parse_float(m_bw.group(1), bw, 0.03, 0.46)
    return fc, bw
