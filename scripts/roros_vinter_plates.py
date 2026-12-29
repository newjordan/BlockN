"""python -m scripts.roros_vinter_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros_vinter import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='fffaf0',frost='d2e6ef',ice='b7cedf',verdigris='318781',red='aa3220',
                  ochre='ec912a',cream='fff1c6',tail='d78238',socket='963922',dog='ffd45c',
                  copper='f38344',leg='6c3825',rail='bd653a',rafter='c16632',king='ffbb58')
    path = OUT/'roros_vinter.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.65,.51,-1],[0,17,0],128,None),
             ('interior',[.51,.32,-1],[-8,33,0],32,(2,-3)),
             ('section',[0,0,-1],[0,22,0],111,(2,5.9)),
             ('joinery',[.28,.5,-1],[-4,21.3,-6],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x+8)<19)&(abs(z)<9)&~np.isin(roles,['snow','ice','frost','verdigris'])
        if i==2:
            return (z<7.3)&(z>4)
        if i==3:
            keep = (abs(x+4)<4)&(abs(z+6)<1)&np.isin(roles,['tail','socket','dog'])
            tri[keep&(roles=='socket')] += [1,0,1]
            tri[keep&(roles=='dog')] -= [0,0,1.65]
            return keep
        return np.ones(len(tri),bool)
    compare('roros_vinter',tri,rgb,views,filters)


if __name__=='__main__':
    main()
