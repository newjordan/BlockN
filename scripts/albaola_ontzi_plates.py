"""python -m scripts.albaola_ontzi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.albaola_ontzi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sleep='b96a3a',sole='17afab',fold='ffc34c',keel='602c1c',rib='df9252',
                  deckbeam='ffcd83',wale='46261e',strake='ba5428',tile='a33a21',glass='7fb8c3',
                  screen='b86d3b',oak='833717',blade='e79e4d',tie='dfa463',sea='28758b')
    name = 'albaola_ontzi'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-1,.36,-.49],[0,11,0],103,None),
             ('interior',[-.68,.64,-1],[0,6,0],66,None),
             ('section',[0,0,-1],[0,12,-12],72,None),
             ('joinery',[.75,.6,-1],[0,1.33,-12],5.3,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = (abs(x)<1)&(z<0)&np.isin(r,['sleep','sole','fold'])
            tri[r=='sole',:,1] += .88
            tri[r=='fold',:,1] += 1.33
            return keep
        if i==1:
            return (y<13.1)&~np.isin(r,['oak','screen','board','knee','hammer','sea'])
        if i==2:
            return (z>=-12)&(z<0)&(r!='sea')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
