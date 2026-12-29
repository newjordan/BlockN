"""python -m scripts.sado_maki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sado_maki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cheek="a34021",spindle="784029",feather="ffbb22",cog="de9e42",boss="ab3021",rope="ebc578",gold="fbbc38",hashira="b53921",stave="edbc73",landing="947053")
    path = OUT/'sado_maki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.64,.52,-1],[0,15,31],91,None),
             ('interior',[.34,.42,-1],[11,3,0],14,(2,-4)),
             ('section',[0,0,-1],[11,12,0],28,(2,0)),
             ('joinery',[.32,.9,-1],[11,1.6,0],8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<8)&(z<8)&(roles!="gold")
        if i==2:
            return abs(z)<3
        if i==3:
            keep = (abs(z)<4)&(x>5)&np.isin(roles,['cheek','cog','boss','spindle','stave','feather'])
            tri[keep&(roles=='cheek')&(y>1.7),:,1] += 2.1
            tri[keep&(roles=='feather'),:,0] += .48
            return keep
        return np.ones(len(tri),bool)
    compare('sado_maki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
