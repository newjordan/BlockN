"""python -m scripts.iwakuni_kagetsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iwakuni_kagetsu import camber, members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='579199',paper='ffebca',lamp='ffaf43',rail='c5331b',gold='ffca53',
                  heel='b15b30',shoe='e4a45c',butterfly='982413',hashira='af3519')
    path = OUT/'iwakuni_kagetsu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.68,-.72],[0,6,0],258,None),
             ('interior',[.46,.29,-1],[30,12,-14],36,(2,-15)),
             ('section',[0,0,-1],[0,7,0],48,None),
             ('joinery',[.38,.48,-1],[1,7.3,-5],3.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-30)<10)&(z<-6)&(z>-23)&(y>0)&~np.isin(roles,['paper','kawara','water','runner','tie'])
        if i==2:
            return (abs(x)<26)&(z<0)&(z>-6.2)&(y<12)&~np.isin(roles,['water','kawara','taruki','fascia'])
        if i==3:
            keep = (z<-4.6)&(roles=='butterfly')&(abs(x-1)<.5)
            tri[keep] += [0,.48,-.55]
            bottom = (tri[:,:,1]-camber(tri[:,:,0],7)).max(1)<.40001
            for role,dx in [('shoe',-.25),('heel',.25)]:
                mask = (z<-4.6)&(abs(x-1)<9)&(roles==role)&bottom
                tri[mask] += [dx,0,0]
                keep |= mask
            return keep
        return np.ones(len(x),bool)
    compare('iwakuni_kagetsu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
