"""python -m scripts.akita_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akita import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffac36',red='ed4022',cream='ffedb0',seal='79252a',rim='331c22',
                  rib='ce6022',ground='564650',board='97634b',culm='938444',extension='bba34b',
                  over='fbb533',under='bf3524',stop='423133',sleeve='609181',paper='fff9ed')
    path = OUT/'akita.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.46,-1],[0,12,0],102,None),
             ('interior',[.85,.24,-1],[0,6,17],15,None),
             ('section',[0,0,-1],[0,16,0],81,None),
             ('joinery',[.47,.3,-1],[0,19,0],2.25,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            return (z>12)&(x<5)&(x>-23)&((roles!="kawara")|(x<0))&(roles!="board")&(roles!="ground")
        if i==2:
            keep = (tri[:,:,2].max(1)>-1.1)&(tri[:,:,2].min(1)<1.1)
            tri[:,:,2] = np.clip(tri[:,:,2],-1.1,1.1)
            return keep
        if i==3:
            tri[:] = stock
            keep = (abs(x)<.4)&(abs(z)<.4)&((tri[:,:,1].min(1)<20.2)&(tri[:,:,1].max(1)>17.8))
            for r,d in [('over',.76),('under',-.76)]:
                tri[roles==r,:,0] += d
            return keep & np.isin(roles,['sleeve','stop','over','under','culm','extension'])
        return np.ones(len(tri),bool)
    compare('akita',tri,rgb,views,filters)


if __name__=='__main__':
    main()
