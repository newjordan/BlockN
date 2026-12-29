"""python -m scripts.orava_zima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.orava_zima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='edf7fb',shake='445064',slate='58647a',copper='649684',gold='ffc141',
                  amber='ffc663',red='952825',cedar='ae693d',queen='e3a957',tusk='ba3825',
                  straining='479892',pew='d28749',rib='b16c36',tie='82452b',floor='c79d71')
    path = OUT/'orava_zima.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.6,-1],[0,13,0],103,None),
             ('interior',[.34,.52,-1],[32,8,0],28,(2,-4)),
             ('section',[0,0,-1],[0,24,0],92,(2,0)),
             ('joinery',[.72,.54,-1],[37,14.44,0],3.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>=22)&(x<43)&(abs(z)<11)&~np.isin(roles,['snow','slate','copper','shake','rib','purlin','stool','gold'])
        if i==2:
            return abs(z)<11
        if i==3:
            keep = (x>32)&(x<39)&(abs(z)<1)&np.isin(roles,['queen','tusk','straining'])
            tri[keep&(roles=='tusk'),:,2] -= 1.02
            return keep
        return np.ones(len(tri),bool)
    compare('orava_zima',tri,rgb,views,filters)


if __name__=='__main__':
    main()
