"""python -m scripts.azuchi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import azuchi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffca52',vermilion='d4381c',rail='ee4325',baluster='ba3418',
                  plaster='393338',sill='e0a346',renji='ecbf79',hashira='cb5233',
                  masu='ecae44',hijiki='b94328',chord='ef9c53',brace='d68840',capital='bf361e')
    path = OUT/'azuchi.glb'
    if '--reload' not in sys.argv:
        export(path,azuchi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.32,-1],[0,16,0],45,None),
             ('interior',[-.45,.59,-1],[-1,15,0],19,(2,-3.45)),
             ('section',[0,0,-1],[0,18,0],40,(2,0)),
             ('joinery',[.6,.33,-1],[1.85,27.35,-7.7],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            return (z<-4.6)&(y>23)&(y<28.7)&(x>-3.4)&np.isin(roles,['masu','makito','hijiki','hashira','nuki','kusabi','outrigger','gold'])
        if i==1:
            return (y<23.1)&(abs(x)<7)&~np.isin(roles,['kawara','taruki','fascia'])
        return np.ones(len(tri),bool)
    compare('azuchi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
