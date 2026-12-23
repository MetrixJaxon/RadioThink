"""RadioThink offline inference, using the model tree adjacent to this script."""
from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'model'
def setup():
    up=MODEL/'upstream/v4'
    rt=MODEL/'runtime'
    os.environ.update(RUNTIME=str(rt),RT4=str(up),RT41=str(MODEL),
                      RT_RUN_DIR=str(ROOT/'training/alignment'),
                      TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_TELEMETRY='1',
                      PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(MODEL))
    return up,rt
def main():
    up,rt=setup()
    if sys.flags.optimize:
        raise SystemExit('Use Python without -O. The original model checks rely on assertions.')
    argv=sys.argv[1:]
    help_flag=not argv or '--help' in argv or '-h' in argv
    if not argv:argv=['--help']
    if help_flag:
        print('RadioThink  |  Default: --model grpo --budget dev')
        print('estimate: [N,2,1024]   recover: [N,2,1024]   stream: [N,4,2,1024]')
        print('Input must be a floating-point NPY file. Use a new NPZ output name.\n')
    if not any(z=='--model' or z.startswith('--model=') for z in argv):
        argv.extend(['--model','grpo'])
    sys.argv[1:]=argv
    import infer41
    opts=infer41.options()
    if opts.model!='small':
        for p in [rt/'encoder.pt',rt/'grpo.pt',rt/'base/weights/merlin/pytorch_model.bin',
                  rt/'base/weights/merlin/tokenizer_config.json',rt/'base/weights/Qwen3-4B-Instruct-2507/config.json']:
            if not p.is_file():raise FileNotFoundError(p)
    if not opts.cpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('CUDA GPU required for 4B models (--model small --cpu runs on CPU; use recheck_results.py or download_weights.py --verify-only offline).')
    infer41.run(opts)
if __name__=='__main__':main()

