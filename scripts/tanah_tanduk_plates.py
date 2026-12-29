"""python -m scripts.tanah_tanduk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tanah_tanduk import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(meranti='ce6036',surian='ffbc65',tusk='26b5ac',ijuk='283345',ink='202839',charcoal='334254',gilt='ffb527',leaf='248576',lacquer='c43722',screen='602021',tip='ffcb51',rib='ab5829',pillar='92362a',tie='d68944')
    name = 'tanah_tanduk'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,.5,-1],[0,17,-9],103,None),
             ('interior',[.55,.24,-1],[0,12,3],31,None),
             ('section',[1,0,0],[28,16,0],36,None),
             ('joinery',[1,.32,-.64],[28,21,0],10,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['meranti','surian','tusk'])&(abs(x-28)<1)
            tri[r=='meranti',:,0] -= 2
            tri[r=='surian',:,0] += 2
            tri[r=='tusk',:,2] -= 3
            return keep
        if i==1:
            return (z>-2)|(np.isin(r,['meranti','surian','tusk','tie','board'])&(z>-14))
        if i==2:
            return (x>26)&(x<28.5)&(z>-15)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
