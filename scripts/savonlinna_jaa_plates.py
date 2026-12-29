"""python -m scripts.savonlinna_jaa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.savonlinna_jaa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(birch='e09643',mast='ad4220',key='ffbc17',linen='fff4d6',blue='2068ab',
                  seat='dc6032',ice='9fd6eb',web='d68942',rib='b35d29',spar='813217')
    path = OUT/'savonlinna_jaa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.55,-.55],[0,12,0],108,None),
             ('interior',[.44,.18,-1],[0,17,-8],46,(2,-10)),
             ('section',[0,0,-1],[0,17,-8],41,(2,-8)),
             ('joinery',[.64,-.36,-1],[-8,5.1,-8],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (z>-16)&(z<(12 if i==1 else -7))&~np.isin(roles,['linen','blue'] if i==1 else [])
        if i==3:
            keep = (abs(z+8)<2)&np.isin(roles,['mast','birch','key'])
            tri[keep&(roles=='birch')] += [0,-3.1,0]
            for s in (-1,1):
                tri[keep&(roles=='key')&((z+8)*s>0)] += [s*.84,-1.32,s*.16]
            return keep
        return np.ones(len(tri),bool)
    compare('savonlinna_jaa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
