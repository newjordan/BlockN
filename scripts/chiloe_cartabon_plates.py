"""python -m scripts.chiloe_cartabon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_cartabon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column="bc6528",rib="993712",hammer="a24212",crook="ee9639",drift="ffca29",cream="fff0cc",honey="f1be81",slate="304152",sea="407d88",fog="689ba1",blue="28556b",glass="171c32",gold="f7b535",ground="879366",runner="a6282c",deck="b58457")
    name = 'chiloe_cartabon'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.87,.53,-1],[0,16,-6],92,None),
             ('interior',[.22,.25,-1],[0,8,21],28,(2,10)),
             ('section',[0,0,-1],[0,11,0],37,(2,0)),
             ('joinery',[.45,.46,-1],[7.6,9,0],10,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=="hammer",:,1] += 1.45
            tri[r=="column",:,0] += 1.45
            tri[r=="drift",:,2] -= 1.7
            return (abs(z)<1)&(x>0)&np.isin(r,["hammer","column","crook","drift"])
        if i==2:
            return abs(z)<4
        if i==1:
            return ~np.isin(r,['slate','sea','fog','rail','spar'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
