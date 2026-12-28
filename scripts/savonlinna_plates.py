"""python -m scripts.savonlinna_plates [--reload]"""
import sys
import numpy as np
from core.architecture.savonlinna import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(copper='41958a',seam='205861',mast='924420',chord='e28f49',fan='ffbd69',
                  heel='bb5725',hook='ffca72',drift='d92d19',velvet='ab2031',bench='e39a49',
                  brass='ffcd50',pipe='b3622f',mouth='361c18',apronwood='e4ac72')
    path = OUT/'savonlinna.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.83,.63,-1],[0,15,11],100,None),
             ('interior',[-.44,.36,-1],[1,17,26],54,None),
             ('section',[0,0,-1],[28,18,0],47,None),
             ('joinery',[.46,.62,-1],[28,20,0],5.5,None)]
    centers = np.empty((len(tri),3))
    for role in np.unique(roles):
        mask = roles==role
        n = {'heel':308,'hook':348}.get(role,12)
        parts = tri[mask].reshape(-1,n*3,3)
        centers[mask] = np.repeat((parts.max(1)+parts.min(1))/2,n,axis=0)
    x,y,z = centers.T

    def filters(i):
        if i==1:
            return (z>11)&~np.isin(roles,['seam','copper'])
        if i==2:
            return (x>8.7)&(z>=-.5)&(z<x*.096)
        if i==3:
            local = (x>24)&(abs(z)<.5)
            tri[local & (roles=='hook'),:,1] += .85
            tri[local & (roles=='drift'),:,1] += 1.99
            tri[local & (z<0),:,2] -= .75
            return local & np.isin(roles,['heel','hook','drift'])
        return np.ones(len(tri),bool)
    compare('savonlinna',tri,rgb,views,filters)


if __name__=='__main__':
    main()
