"""Optional adapter to the author-supplied DeeperHistReg API."""
import argparse
import json
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source-ihc',required=True)
    p.add_argument('--target-he',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--parameters',help='Explicit JSON parameters, otherwise installed-version default initial nonrigid')
    a=p.parse_args()
    for path in [a.source_ihc,a.target_he]:
        if not Path(path).is_file(): raise FileNotFoundError(path)
    import deeperhistreg
    parameters=json.loads(Path(a.parameters).read_text()) if a.parameters else deeperhistreg.configs.default_initial_nonrigid()
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
    (output/'requested_parameters.json').write_text(json.dumps(parameters,indent=2),encoding='utf-8')
    deeperhistreg.run_registration(source_path=Path(a.source_ihc),target_path=Path(a.target_he),output_path=output,
        registration_parameters=parameters,case_name='SynHP_IHC_to_HE',save_displacement_field=True,
        copy_target=True,delete_temporary_results=False,temporary_path=None)
