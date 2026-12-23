"""Same prediction-only evaluation harness with label access isolated to the scoring process."""
import numpy as np,json
from pathlib import Path
import score
P=Path(__file__).resolve().parents[1]
B=P/'guarded'
def controls(tag,y,q):
    out={'neutral_v3':score.summary(y,q)}
    replay=P/'stage/merged'/('raw_'+tag+'.npz')
    if replay.exists():out['replay_v3']=score.summary(y,np.load(replay)['qpred'])
    orig=P/'stage/tools'/(tag+'.npz')
    exact=json.loads((P/'results/classical_replay.json').read_text())
    if tag in exact:out['old_dsp']=exact[tag]
    if orig.exists():
        with np.load(orig) as a:
            out['combined_physics']=score.summary(y,a['cycle'][:,:1])
    with np.load(B/'stage/tools'/(tag+'.npz')) as z:
        out['psd']=score.summary(y,z['base'][:,:2])
        out['clean_cyclic_rule']=score.summary(y,z['cycle'][:,:1])
    d=np.load(B/'artifacts/predictions'/('neural_'+tag+'.npz'))
    out['neural']=score.summary(y,d['potential'][:,0])
    return out
def run():
    assert (B/'config/frozen_manifest.json').is_file()
    score.R=B;score.S=P/'stage';score.controls=controls
    report={}
    for tag in ('source_dev','sim_dev','stress_dev','archive','source_hold','sim_hold','stress_hold','b210'):
        report[tag]=score.metrics(tag)
        print(tag,report[tag]['fusion']['single']['budget']['50']['mae'])
    (B/'results/metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('COMMITTED')
if __name__=='__main__':run()

