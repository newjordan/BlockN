"""python -m scripts.tottori_ame_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tottori_ame import members, height
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(beni='e23a31',ai='224890',jade='14978a',gold='ffc446',pearl='fff7dd',
                  pillar='b52f1b',seat='b63623',rib='ffae59',stay='df8540',guide='bb6231',
                  collar='eb954a',tusk='ffdb35',shuttle='9a2919',kurin='ffcb39')
    path = OUT/'tottori_ame.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    h = height(.25)-.5
    views = [('exterior',[.35,1,-1],[0,10,0],118,None),
             ('interior',[.58,.4,-1],[33,10,0],32,(2,-1)),
             ('section',[0,0,-1],[0,24,0],103,(2,-.25)),
             ('joinery',[.55,.45,-1],[33,h,0],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>18)&(abs(z)<13)
        if i==2:
            return abs(z)<12
        if i==3:
            keep = (x>30)&(abs(z)<2)&np.isin(roles,['guide','collar','tusk','shuttle'])
            tri[keep&(roles=='collar')] += [0,1.7,0]
            tri[keep&(roles=='tusk')] += [0,-1.35,0]
            return keep
        return np.ones(len(tri),bool)
    compare('tottori_ame',tri,rgb,views,filters)


if __name__=='__main__':
    main()
