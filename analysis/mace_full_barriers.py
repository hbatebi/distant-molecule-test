"""Full barriers of MACE-OMOL and MACE-POLAR-1-M: python mace_full_barriers.py <omol.model> <polar-m.model>"""
import json,sys,torch,numpy as np
from pathlib import Path
from ase import Atoms
from mace.calculators import MACECalculator
ROOT=Path(__file__).resolve().parent.parent;D=json.load(open(ROOT/'experiments/absolute/data/absolute.json'));torch.set_num_threads(4);K=23.060548;O={}
for m,p,kw in(('MACE-OMOL',sys.argv[1],{}),('MACE-POLAR-M',sys.argv[2],dict(model_type='PolarMACE'))):
    c=MACECalculator(model_paths=p,device='cpu',default_dtype='float64',**kw);E={}
    for k,v in D['structures'].items():
        a=Atoms(v['z'],v['x']);a.info.update(charge=0,spin=1,external_field=[0.,0.,0.]);a.calc=c;E[k]=float(a.get_potential_energy())*K
    B={r:E[x[0]]-sum(E[y] for y in x[1:]) for r,x in D['reactions'].items()};O[m]=dict(energies_kcal=E,barriers=B)
    ref={r:D['structures'][x[0]]['E']-sum(D['structures'][y]['E'] for y in x[1:]) for r,x in D['reactions'].items()};print(m,{r:round(B[r]-ref[r],2) for r in B},flush=True)
json.dump(O,open(ROOT/'results/mace_full_barriers.json','w'),indent=1)
