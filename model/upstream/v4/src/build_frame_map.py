"""Validate frame boundaries locally, without importing or running any radio controller.
Only a list of burst counts and input hashes leaves this process.
"""
from pathlib import Path
from itertools import groupby
import hashlib,json,sys
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(home):
    path=home/'src/capture_b210_benchmark_suite.py'
    script=path.read_text(encoding='utf-8-sig')
    assert all(k in script for k in ('range(0, len(sub_sp), 16)','range(0, len(off_waves), 16)',
        'c_iq.append(iq_2x)','b_cor_iq.append(cor_2x)','rx_d["p_noise_full"] * sym_rate_true'))
    manifest=json.loads((home/'capture_manifest.json').read_text(encoding='utf-8-sig'))
    panel=home/'val_panels/task3_4_param_recovery_panel.npz'
    assert digest(panel)==manifest['files_sha256'][panel.name]
    log=home/'frame_timing_logs.json'
    rows=json.loads(log.read_text(encoding='utf-8-sig'))
    h2a=[i['stage'] for i in rows if i['stage'].startswith('H2A_tx')]
    h2b=[i['stage'] for i in rows if i['stage'].startswith('H2B_off')]
    assert [len(list(g)) for k,g in groupby(h2a)]==[5]*5
    assert [len(list(g)) for k,g in groupby(h2b)]==[4]*6
    assert sum(v['stage'].startswith('H2B_ref') for v in rows)==len(h2b)
    assert manifest['counts']['H2A_blind_multirate_rolloff_bursts']==360
    assert manifest['counts']['H2B_wideband_subband_paired_bursts']==360
    info=dict(h2a=[16,16,16,16,8]*5,h2b=[16,16,16,12]*6,files={k.name:digest(k) for k in (log,path,panel)},
         provenance='Reconstructed from capture script append order plus frame log counts. No receiver, gain, modulation or trial indices are provided to the predictor. Batches share a single radio and are not independent devices.')
    target=Path(__file__).resolve().parents[1]/'config/frame_map.json'
    target.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print('verified',len(h2a),len(h2b),sum(info['h2a']),sum(info['h2b']))
if __name__=='__main__':main(Path(sys.argv[1]))
