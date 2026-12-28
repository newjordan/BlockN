"""python -m scripts.soribashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import soribashi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc041',standard='dc3217',rail='cf290e',black='202131',
                  spindle='e85925',saddle='bc632d',oak='ffb12a',rib='712c20',cleat='eda75b')
    path = OUT/'soribashi.glb'
    if '--reload' not in sys.argv:
        export(path,soribashi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.63,.68,-1],[0,8,0],114,None),
             ('interior',[1,.34,-.4],[40,9,0],19,(0,41)),
             ('section',[0,0,-1],[0,10,0],100,(2,0)),
             ('joinery',[.85,.55,-1],[.99,18.2,-4.1],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>30)&(abs(z)<7)&(~np.isin(roles,["kawara","taruki","fascia","ishi","board"]))
        if i==2:
            return abs(z)<7
        if i==3:
            keep = (x>0)&(x<2)&(z<0)&(y>16)&np.isin(roles,['saddle','standard','oak'])
            tri[keep&(roles=='oak'),:,0] += .84
            tri[keep&(roles=='standard'),:,1] += 1.15
            return keep
        return np.ones(len(tri),bool)
    compare('soribashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
