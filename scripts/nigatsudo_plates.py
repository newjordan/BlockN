"""python -m scripts.nigatsudo_plates [--reload]"""
import sys
import numpy as np
from core.architecture import nigatsudo
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tusk='ffba27',fork='b54224',arm='cb8d51',lip='cb8d51',mast='86432a',
                  deck='da9e56',rail='ab3119',brush='ec8227',torch='c69044',gilt='edb448',
                  paper='fff0cb',plinth='9d9582',gold='efba42',shore='ae5e32')
    path = OUT/'nigatsudo.glb'
    if '--reload' not in sys.argv:
        export(path,nigatsudo.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.55,-1],[0,17,-16],84,None),
             ('interior',[.48,.62,-1],[0,21,-6],35,None),
             ('section',[-1,0,0],[0,20,-19],80,(0,0)),
             ('joinery',[1,.65,-1],[2,17,-18.7],4.8,None)]

    original = []
    def filters(i):
        if i==1:
            keep = (tri[:,:,1].min(1)<24.9) & (tri[:,:,2].max(1)>-21.01)
            # Clip a copy for the interior; preserve original stock for section.
            original[:] = [tri[:,:,1].copy()]
            np.minimum(tri[:,:,1],24.9,out=tri[:,:,1])
            return keep & (tri[:,:,2].min(1)>=-21.001)
        if i==2:
            tri[:,:,1] = original.pop()
        if i==3:
            keep = np.isin(roles,['fork','arm','lip','mast','tusk']) & (abs(tri[:,:,0].mean(1)-2)<1) & (tri[:,:,2].min(1)<-17)
            tri[roles=='tusk',:,0] += 1.15
            tri[roles=='fork',:,1] += .55
            return keep
        return np.ones(len(tri),bool)
    compare('nigatsudo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
