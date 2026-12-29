"""python -m scripts.korcula_galija_plates [--reload]"""
import sys
import numpy as np
from core.architecture.korcula_galija import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heart='ad4c21',oak='efad5b',dog='1bbcb2',lagoon='167c83',gold='ffc453',
                  clinker='bd5524',rib='f8b365',bench='ad5824',post='7a341b',arch='cf7339',
                  brace='bb5723',tile='b34324',clay='da6230',web='ea983f',spoke='ef892b')
    path = OUT/'korcula_galija.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.56,1],[0,11,-5],130,None),
             ('interior',[.48,.77,1],[0,4,14],31,None),
             ('section',[0,0,1],[0,15,0],34,None),
             ('joinery',[1,.65,.45],[0,1.3,3],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            frame = np.isin(roles,['post','ishi'])&(x<0)&(z>1)&(y>0)
            boat = np.isin(roles,['rib','gold','lagoon','clinker','stem','bench','crib',
                                  'board','oak','heart','dog'])&(y<10)&(z>-.5)
            return (abs(x)<10)&(frame|boat)
        if i==2:
            return (abs(x)<10)&(((z<.5)&(z>-5))|(roles=="purlin"))
        if i==3:
            keep = (abs(z-3)<4)&np.isin(roles,['heart','oak','dog'])
            tri[keep&(roles=='heart'),:,1] += .37
            tri[keep&(roles=='oak'),:,1] -= .37
            dogs = keep&(roles=='dog')
            tri[dogs,:,0] += 1.25
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('korcula_galija',tri,rgb,views,filters)


if __name__=='__main__':
    main()
