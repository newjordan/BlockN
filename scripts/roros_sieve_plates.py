"""python -m scripts.roros_sieve_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros_sieve import bearing, members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='438580',mast='992e20',king='be482a',spire='ffcb54',pale='cf4931',
                  wedge='ffbd32',journal='348886',pilecap='874122',tenon='e58439',
                  grizzly='ffa345',mesh='734330',rim='ac3618',axle='ffca53',tie='dc7432')
    path = OUT/'roros_sieve.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.25,.65,-1],[0,19,31],161,None),
             ('interior',[.68,.57,-1],[0,14,45],28,None),
             ('section',[-1,0,0],[0,28,45],61,None),
             ('joinery',[-1,.46,-.6],[-1.46,3.7,26],4.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<z*.075)&(x>-z*.2283)&(y<30.48)&(z>23)
        if i==2:
            return (abs(x)<z*.075)&(z>20)&(roles!="kawara")
        if i==3:
            keep = np.zeros(len(x),bool)
            for role,mesh in bearing():
                ids = np.flatnonzero(roles==role).reshape(-1,len(mesh.faces))
                centers = tri[ids].mean((1,2))
                selected = ids[(abs(centers[:,0]+1.46)<.25)&(abs(centers[:,2]-26)<.25)]
                assert len(selected)==1
                keep[selected] = True
            tri[roles=='wedge',:,0] -= 1.25
            tri[np.isin(roles,['journal','tenon']),:,1] += .8
            return keep
        return np.ones(len(tri),bool)
    compare('roros_sieve',tri,rgb,views,filters)


if __name__=='__main__':
    main()
