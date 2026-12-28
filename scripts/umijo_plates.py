"""python -m scripts.umijo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.umijo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tide='398495',gilt='ffbf36',oni='282d36',boss='b7512f',rib='964522',
                  plank='e5ae6c',trunnion='eb9f36',liner='469890',housing='c98141',
                  dog='465065',strap='465065',pile='593929',hashira='572d21')
    path = OUT/'umijo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.51,.6,-1],[0,8,9],82,None),
             ('interior',[.56,.68,-1],[0,9,0],16,None),
             ('section',[0,0,-1],[0,12,0],55,(2,0)),
             ('joinery',[.75,.56,-1],[-6,6.7,-15.1],3.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<10.5)&(z>-2.3)&(z<3)&~np.isin(roles,['plaster','renji'])
        if i==3:
            keep = (z<-14.3)&np.isin(roles,['trunnion','liner','housing','boss','rib','dog','strap','bolster','pile'])
            tri[roles=='strap',:,1] += .52
            tri[roles=='liner',:,2] -= .65
            return keep | (roles=='trunnion')
        return np.ones(len(tri),bool)
    compare('umijo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
