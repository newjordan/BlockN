"""python -m scripts.hibiki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hibiki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bronze='32766a',rib='d9a447',stud='fec566',boss='df9443',river='357b90',
                  cheek='b6542a',peg='eaba53',button='3e847b',rocker='e59639',arm='d38142',
                  shumoku='d9a462',hanger='b53820',chord='9b2718',web='cb783e',bank='697562',
                  clerestory='ca4023',plate='ac321f',renji='ad2b19')
    path = OUT/'hibiki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.43,-1],[0,7,0],137,None),
             ('interior',[.41,.22,-1],[3,12,0],35,None),
             ('section',[0,0,-1],[0,15,0],80,(2,0)),
             ('joinery',[1,.35,-.52],[8,20,-1.1],3.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<26)&(z>-7)&(y<23)
        if i==2:
            return (abs(x)<39)&(y>=-3)
        if i==3:
            keep = (abs(x-8)<1.7)&(z<0)&np.isin(roles,['cheek','peg','button','arm','rocker'])
            tri[roles=='cheek',:,2] += np.sign(z[roles=='cheek']+.8)[:,None]*.5
            tri[roles=='button',:,2] += np.sign(z[roles=='button']+.8)[:,None]*.85
            tri[roles=='peg',:,2] -= 1.78
            return keep
        return np.ones(len(tri),bool)
    compare('hibiki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
