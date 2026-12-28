"""python -m scripts.tottori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tottori import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(dune='948052',court='80684c',pier='ac4524',banner='d73418',rail='cc4927',
                  bow='bf7135',leaf='55823e',nashi='ffcb48',lath='657633',dog='ef4321',
                  wheel='a84f20',tooth='ffba41',guide='d69654',bush='f6cc66',drum='bb7441')
    path = OUT/'tottori.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.65,-1],[0,14,15],166,None),
             ('interior',[.21,.25,-1],[0,19,6],31,None),
             ('section',[0,0,-1],[0,13,0],96,None),
             ('joinery',[-1,.38,-.53],[-5,22.3,-34],4.8,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        tri[:] = stock
        if i in (1,2):
            keep = (tri[:,:,2].max(1)>-.25)&(tri[:,:,2].min(1)<(20 if i==1 else .25))
            tri[:,:,2] = np.clip(tri[:,:,2],-.25,20 if i==1 else .25)
            return (keep & (abs(x)<8)) if i==1 else (keep | (roles=="dune"))
        if i==3:
            keep = (abs(x+5)<2)&(abs(z+34)<1.5)&np.isin(roles,'bearing bush shaft drum wheel tooth dog guide back'.split())
            tri[np.isin(roles,['wheel','tooth']),:,0] -= .85
            tri[roles=='dog',:,0] -= .85
            tri[roles=='dog',:,1] += .18
            return keep
        return np.ones(len(tri),bool)
    compare('tottori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
