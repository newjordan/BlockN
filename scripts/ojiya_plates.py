"""python -m scripts.ojiya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ojiya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(peg='ffbb32',cheek='bd5024',hub='108b95',arm='289799',stop='e59832',
                  paper='fff1cf',rail='ca3922',shaft='e25624',stile='ffc447',indigo='264a98',
                  ramie='fff6db',heddle='f4cb69',ridge='da7422',strut='c77832',mast='9c472b')
    path = OUT/'ojiya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.56,1],[0,8,0],154,None),
             ('interior',[.78,.45,1],[0,3,0],12,None),
             ('section',[0,0,1],[0,12,0],32,None),
             ('joinery',[.58,.4,1],[0,5,0],2.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5)&(abs(z)<4)&(y<7)&(y>=0)
        if i==2:
            return (abs(x)<9)&(abs(z)<2.1)
        if i==3:
            keep = (abs(x)<1.3)&(abs(z)<.6)&(abs(y-5)<.7)&np.isin(roles,['arm','hub','cheek','peg','stop'])
            for s in (-1,1):
                tri[keep&(roles=='cheek')&(s*z>0),:,2] += s*.32
                tri[keep&(roles=='stop')&(s*z>0),:,2] += s*.51
            tri[keep&(roles=='peg'),:,2] += 1.4
            return keep
        return np.ones(len(tri),bool)
    compare('ojiya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
