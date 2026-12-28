"""python -m scripts.marae_plates [--reload]"""
import sys
import numpy as np
from core.architecture.marae import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='71644b',barge='c73621',shell='fff0bb',ebony='2e2021',
                  fork='b63620',mast='992917',tahuhu='d88345',flax='ffe36b',
                  pou='b33322',rib='ac301a',reed='aa703e',rush='cb904d',panel='86381f')
    path = OUT/'marae.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.32,-1],[0,7,0],81,None),
             ('interior',[.43,.28,-1],[0,8,1],52,(2,-8)),
             ('section',[0,.04,-1],[0,9,0],45,None),
             ('joinery',[.53,.65,-1],[0,16.7,0],7,None)]

    original = tri[:,:,2].copy()
    def filters(i):
        tri[:,:,2] = original
        x,y,z = tri.mean(1).T
        if i==1:
            tri[:,:,2] = tri[:,:,2].clip(max=13)+.001*tri[:,:,2]
            return (tri[:,:,2].min(1)<13)&~np.isin(roles,['reed','rush','cap','batten'])
        if i==2:
            mask = (tri[:,:,2].min(1)<1.4)&(tri[:,:,2].max(1)>-1.4)
            tri[mask,:,2] = tri[mask,:,2].clip(-1.4,1.4)+.001*tri[mask,:,2]
            return mask
        if i==3:
            keep = (abs(z)<6)&np.isin(roles,['fork','tahuhu','flax'])
            tri[keep,:,2] = np.where(abs(tri[keep,:,2])>.6,np.sign(tri[keep,:,2])*(.6+.25*(abs(tri[keep,:,2])-.6)),tri[keep,:,2])
            tri[keep&(roles=='tahuhu')] += [0,.9,0]
            for sign in (-1,1):
                tri[keep&(roles=='flax')&(sign*z>0)] += [0,.3,sign*2.2]
            return keep
        return np.ones(len(tri),bool)
    compare('marae',tri,rgb,views,filters)


if __name__=='__main__':
    main()
