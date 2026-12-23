"""v4b safety checks for frequency correction. Applied before optional second read."""
from pathlib import Path
import numpy as np
from frequency import BANDS,PortableForest,R
class CarrierGuard:
    def __init__(self):
        self.model=PortableForest(R/'weights/frequency/guard.npz')
    def choose(self,v,candidates):
        n=len(BANDS)
        values=self.model.predict(v).reshape(-1,n,3)
        # Columns are local coherence, global coherence and absolute frequency error.
        gain=values-values[:,0:1,:]
        # Limit the extra phase rotation over one 64-sample local block to pi radians.
        near=np.abs(candidates-candidates[:,:1])<=.5/64.
        eligible=(gain[:,:,0]>=0.)&(gain[:,:,1]>0.)&(gain[:,:,2]<=0.)&near
        # Disallow a low-coherence harmonic pick if the model itself lacks support.
        eligible&=values[:,:,1]>=.45
        eligible[:,0]=True
        return np.argmax(np.where(eligible,values[:,:,1],-1.),1)

