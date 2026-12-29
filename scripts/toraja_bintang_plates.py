"""python -m scripts.toraja_bintang_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toraja_bintang import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='b69162',scarlet='c5381c',ivory='fff0bb',ochre='ffb62b',pad='685548',
                  straw='aa7748',reed='76503b',bamboo='986136',spine='dc7631',peg='ffca36',
                  fork='913121',coal='2a1e21',rib='efad54',hearth='fed078',runner='ae4925')
    name = 'toraja_bintang'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,1,-1],[0,7,0],137,None),
             ('interior',[.39,.36,-1],[0,7,43],23,None),
             ('section',[0,0,-1],[0,9,41],22,(2,41)),
             ('joinery',[.85,.68,-1],[0,19.6,29],6.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>22)&(z<60)&(abs(x)<2)&np.isin(r,['fork','spine','peg'])
            tri[keep&(r=='spine'),:,1] += 1.65
            for sign in (-1,1):
                tri[keep&(r=='peg')&((z-29)*sign>0)] += [2.1,.378*sign,0]
            return keep
        if i==1:
            return (z>32)&(abs(x)<6.1)&~np.isin(r,['reed','bamboo','straw','rib','crown','spine','runner','earth','fork','peg'])
        if i==2:
            return (z>23)&(tri[:,:,2].min(1)<49)&(abs(x)<9)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
