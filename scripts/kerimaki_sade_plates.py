"""python -m scripts.kerimaki_sade_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kerimaki_sade import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer='ec913a',beam='ad4821',dog='0edac1',ring='8d4727',rib='be602c',
                  slate='282239',ash='514354',blue='344157',apron='235854',pine='ebaf53',cheek='c17a35',
                  copper='206565',sea='2d867c',patina='489785',trim='fff5cb',gilt='ffc132',
                  glass='49adbb',honey='ffcf66',mast='793821',floor='dc9756',pew='97411e')
    name = 'kerimaki_sade'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.68,.53,-1],[0,18,0],83,None),
             ('interior',[.48,.31,-1],[0,15,3],39,None),
             ('section',[0,0,-1],[0,23,0],76,(2,-.05)),
             ('joinery',[.77,.49,-1],[0,21.5,9],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return ((z>0)|np.isin(r,['altar','floor']))&~np.isin(r,['ash','blue','slate','patina','sea','copper','apron','cheek'])
        if i==2:
            return ((z>-2)&(z<5))|(r=='floor')
        if i==3:
            keep = (abs(x)<.9)&(z>7)&np.isin(r,['beam','hammer','dog'])
            tri[r=='dog',:,1] -= .45
            tri[r=='hammer',:,1] += 1.66
            tri[r=='dog',:,0] += np.where(z[r=='dog']<9,-1,1)[:,None]
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
