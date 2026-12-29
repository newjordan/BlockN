"""python -m scripts.chiloe_costilla_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_costilla import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bow="9b4525",keel="cf7338",peg="ffca29",cream="fff0cc",honey="f1be81",slate="304152",sea="407d88",fog="689ba1",blue="28556b",glass="171c32",gold="f7b535",ground="879366",runner="a6282c",deck="b58457")
    name = 'chiloe_costilla'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.87,.53,-1],[0,16,-6],92,None),
             ('interior',[.22,.25,-1],[0,8,21],28,(2,10)),
             ('section',[0,0,-1],[0,11,0],33,(2,0)),
             ('joinery',[.5,.65,-1],[0,18.3,0],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='keel',:,0] -= 2.1
            tri[r=='bow',:,0] += 2.1
            tri[r=='peg',:,2] -= 1.3
            return (abs(z)<1)&np.isin(r,['bow','keel','peg'])
        if i==2:
            return abs(z)<4
        if i==1:
            return ~np.isin(r,['slate','sea','fog','rail','spar'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
