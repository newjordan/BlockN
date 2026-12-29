"""python -m scripts.dong_san_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dong_san import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(warp="ed7233",weft="ffc350",dog="00bebc",mast="97401e",red="c33822",gold="ffc24e",rib="d39257",hide="f4d59f",stave="b73327",rail="e69245",ring="ba5227")
    name = 'dong_san'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.32,-1],[0,20,-2],77,None),
             ('interior',[.54,.29,-1],[0,8,0],19,None),
             ('section',[-1,0,0],[0,24,0],55,(0,0)),
             ('joinery',[.84,.74,-1],[-1.9,8.65,-1.9],3.9,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = ((y<9.3)|(r=="mast")) &(abs(x)<6)&np.isin(r,['mast','warp','weft','dog'])
            tri[r=='dog',:,1] += .85
            return keep
        if i==2:
            return abs(x)<12
        if i==1:
            return (abs(x)<12)&(y<11.6)&((r!="red")|(np.hypot(x,z)<7))&(z>-4)&~np.isin(r,['kawara','rib','gold'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
