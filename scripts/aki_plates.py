"""python -m scripts.aki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heart='ae4826',sap='ffbc65',oak='10b9ac',pillar='be3620',
                  web='ffd693',hanger='bf6432',string='863b26',paper='fff5ca',
                  ink='171527',range='cfab7a',veranda='ce4021',renji='edb262')
    path = OUT/'aki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.85,.45,-1],[0,8,0],115,None),
             ('interior',[.23,.12,-1],[0,9,11],41,(2,-2)),
             ('section',[0,0,-1],[0,9,0],54,(2,-1)),
             ('joinery',[.41,.32,-1],[1,17.4,0],2.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,["kawara","rafter","ridge","purlin"])
        if i==3:
            keep = np.isin(roles,['heart','sap','oak'])&(abs(z)<1)&(x>0)&(x<2)&(y>16)
            tri[keep&(roles=='oak'),:,2]-=1
            tri[keep&(roles=='heart')&(y>17.4),:,1]+=.42
            tri[keep&(roles=='heart')&(y<17.4),:,1]-=.42
            return keep
        return np.ones(len(tri),bool)
    compare('aki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
