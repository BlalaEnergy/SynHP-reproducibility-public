"""Check the public software workflow using synthetic data."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='outputs/software_smoke')
    p.add_argument('--with-architectures', action='store_true', help='Also run training, evaluation and inference when compatible model modules are installed.')
    a=p.parse_args()
    if a.with_architectures:
        from synhp.model import source_architectures_available
        if not source_architectures_available():
            p.error('Compatible anatomical architecture modules are required; see README.md.')
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
    data=output/'data';commands=[]
    def run(*args):
        command=[sys.executable,*map(str,args)]
        result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
            env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUTF8='1'))
        commands.append({'command':command[1:],'exit_code':result.returncode,'output':result.stdout})
        (output/'software_validation.json').write_text(json.dumps({'scope':'SYNTHETIC SOFTWARE CHECK ONLY; NOT PAPER RESULTS','commands':commands},indent=2),encoding='utf-8')
        if result.returncode: raise RuntimeError(result.stdout)
        print(result.stdout[-1400:])
    run('-m','unittest','discover','-s','tests','-v')
    run('scripts/make_demo.py','--output',data)
    config=json.loads((data/'config.json').read_text())
    config['output']=str(output/'training')
    (data/'config.json').write_text(json.dumps(config,indent=2))
    run('scripts/manifest.py',data/'manifest.csv')
    run('scripts/templates.py','--manifest',data/'manifest.csv','--output',data/'templates','--size','32','--count','2')
    if a.with_architectures:
        run('scripts/train.py','--config',data/'config.json')
        run('scripts/evaluate.py','--checkpoint',output/'training/best.pt','--manifest',data/'manifest.csv','--output',output/'evaluation')
    run('scripts/extract_hsv.py','--manifest',data/'manifest.csv','--config','configs/hsv.json','--output',output/'features.csv')
    run('scripts/regression.py','--features',output/'features.csv','--targets',data/'targets.csv','--output',output/'regression')
    if a.with_architectures:
        run('scripts/predict.py','--checkpoint',output/'training/best.pt','--images',data,'--output',output/'inference')
    print('Synthetic software validation passed for the selected workflow.')
