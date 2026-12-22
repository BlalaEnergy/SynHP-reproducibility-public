"""Create explicit configs replacing manual commenting of model variants."""
import argparse
import json
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='configs/experiments');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    base=json.loads(Path('configs/anatomical.json').read_text(encoding='utf-8'))
    definitions={
        'vit':({'use_kan':False,'extra_residual':False},1,0,0),
        'vit_kan':({'use_kan':True,'extra_residual':False},1,0,0),
        'vit_res':({'use_kan':False,'extra_residual':True},1,0,0),
        'vit_res_kan':({'use_kan':True,'extra_residual':True},1,0,0),
        'commented_vit_encoder_kan_linear_head':({'kan_in_blocks':True,'kan_in_head':False,'extra_residual':True},1,0,0),
        'uct':({'use_cbam':False,'use_ccsa':False},0,1,0),
        'uct_ccsa':({'use_cbam':False,'use_ccsa':True},0,1,0),
        'uct_ecct':({'use_cbam':True,'use_ccsa':False},0,1,0),
        'uct_ccsa_ecct':({'use_cbam':True,'use_ccsa':True},0,1,0),
        'joint_no_constraint':({'extra_residual':True,'use_kan':True,'use_cbam':True,'use_ccsa':True},1,1,0),
        'joint_historical_hard':({'extra_residual':True,'use_kan':True,'use_cbam':True,'use_ccsa':True},1,1,1),
        'joint_corrected_soft':({'extra_residual':True,'use_kan':True,'use_cbam':True,'use_ccsa':True},1,1,1),
    }
    for name,(options,alpha,beta,gamma) in definitions.items():
        options=dict(base.get('model_options',{}),**options)
        c=dict(base,output='outputs/'+name,model_options=options,alpha=alpha,beta=beta,gamma=gamma,
               loss_mode='historical_hard' if name=='joint_historical_hard' else 'soft',
               segmentation_loss='source_weighted',experiment_name=name,
               evaluation_task='classification' if beta==0 else 'segmentation' if alpha==0 else 'joint')
        (out/(name+'.json')).write_text(json.dumps(c,indent=2),encoding='utf-8')
    print('Created',len(definitions),'explicit experiment configs. These are rerun definitions, not historical results.')
