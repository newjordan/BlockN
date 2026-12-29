"""python -m scripts.roros_krone_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros_krone import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hook='cd6237',knee='f8b458',pin='94232a',snow='dae8ed',tar='26384a',scale='40546a',gold='f1b554',prow='ba4425',eye='222222',stave='723c2a',amber='ffa539',lancet='ffbe42',light='ffee97',pale='432827',crest='913820',mast='ab5633')
    path = OUT/'roros_krone.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.57,1],[0,17,0],88,None),
             ('interior',[.35,.49,-1],[0,24,0],21,(2,0)),
             ('section',[0,0,-1],[0,26,0],76,(2,0)),
             ('joinery',[.48,.45,1],[5.7,23.5,0],8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x*x+z*z<93)&(y<31)&~np.isin(roles,['scale','tar','rib','crest'])
        if i==2:
            return abs(z)<9.5
        if i==3:
            keep = (x>2.99)&(abs(z)<.7)&np.isin(roles,['hook','knee','pin','stave'])&(x<9)&(y>10)
            tri[keep&(roles=='hook'),:,1] += 1.25
            tri[keep&(roles=='pin'),:,2] += 1.65
            return keep
        return np.ones(len(x),bool)
    compare('roros_krone',tri,rgb,views,filters)


if __name__=='__main__':
    main()
