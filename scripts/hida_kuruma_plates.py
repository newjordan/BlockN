"""python -m scripts.hida_kuruma_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_kuruma import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='617f77',hashira='be4423',brocade='b71e21',gold='ffbf39',lantern='fff4ba',
                  rail='ce3620',link='de4131',eye='df8b29',pin='483022',stop='ffe053',foot='36a493',
                  head='36a493',plank='e0b16c',finial='ffc33a',stage='c68c58',rim='503029',masu='efa634')
    path = OUT/'hida_kuruma.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.84,1],[0,14,0],136,None),
             ('interior',[.36,.35,-1],[0,6,-40],20,None),
             ('section',[1,0,0],[0,14,-34],43,None),
             ('joinery',[.62,.42,1],[3,5,-26],12,None)]
    x,y,z = tri.mean(1).T
    first = (abs(x)<8)&(z<-18)&(y>=0)

    def filters(i):
        if i==1:
            return first&((z>-44.9)|(y<3.64))&(z<-33)&(y<10.03)&~np.isin(roles,['taruki','kawara','fascia'])
        if i==2:
            return first&(x<.25)
        if i==3:
            keep = first&(x>0)&np.isin(roles,['head','foot','pin','link','eye','stop','runner'])
            tri[keep&np.isin(roles,['eye','link']),:,0] += .85
            tri[keep&(roles=='stop')&(x>2),:,0] += 1.35
            tri[keep&(roles=='stop')&(x<2),:,0] -= .35
            tri[keep&(roles=='pin'),:,0] += 2.95
            return keep
        return np.ones(len(tri),bool)
    compare('hida_kuruma',tri,rgb,views,filters)


if __name__=='__main__':
    main()
