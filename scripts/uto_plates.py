"""python -m scripts.uto_plates [--reload]"""
import sys
import numpy as np
from core.architecture import uto
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lacquer='332d31',cheekpost='ca8148',core='a45023',tongue='ebaf63',
                  peg='ffdb42',tie='ac6126',step='aaa28a',renji='996043',girder='955b36')
    path = OUT/'uto.glb'
    if '--reload' not in sys.argv:
        export(path,uto.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.65,.42,-1],[18,13,0],66,None),
             ('interior',[.38,.81,-1],[0,13,0],19,(2,-4)),
             ('section',[0,0,-1],[21,15,0],72,(2,0)),
             ('joinery',[.68,.45,-1],[-7,10.88,-6.4],2.05,None)]

    def filters(i):
        if i==3:
            keep = np.isin(roles,['cheekpost','core','tie','tongue','peg']) & (tri[:,:,2].max(1)<-5) & (tri[:,:,1].min(1)<11.9)
            tri[(roles=='cheekpost') & (tri[:,:,2].mean(1)<-6),:,2] -= .63
            tri[roles=='peg',:,2] -= .34
            return keep
        if i==1:
            return (tri[:,:,1].min(1)<15.2)&~np.isin(roles,['kawara','taruki','fascia'])
        return np.ones(len(tri),bool)
    compare('uto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
