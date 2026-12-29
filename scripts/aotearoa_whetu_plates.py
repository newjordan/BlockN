"""python -m scripts.aotearoa_whetu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aotearoa_whetu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sand='bb936a',ink='282236',red='af271b',reed='e4ab64',ivory='fff3cf',
                  barge='d33416',totara='923b20',spine='d57432',flax='ffcf46',cord='ffe996',
                  hull='b25629',rib='562122',thwart='eaaa5c',star='ffd244',marker='891d12')
    name = 'aotearoa_whetu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.76,1.7,-1],[0,5,0],122,None),
             ('interior',[.35,.62,-1],[0,4,34],19,(2,27)),
             ('section',[0,0,-1],[0,7,39],27,(2,38)),
             ('joinery',[.85,.48,-1],[0,13.8,19],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>16)&(z<21)&np.isin(r,['totara','spine','flax'])
            tri[keep&(r=='flax')&(z<19),:,2] -= 1.1
            tri[keep&(r=='spine'),:,1] += .69
            return keep
        if i in (1,2):
            return ((z>16)&(abs(x)<13))|(r=='sand')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
