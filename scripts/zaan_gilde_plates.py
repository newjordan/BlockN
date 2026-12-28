"""python -m scripts.zaan_gilde_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zaan_gilde import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbd34',cream='fff1d0',jade='16736a',pine='225041',glass='21334b',
                  oxblood='933822',water='467886',quay='665448',kawara='ad4728',
                  blade='7e8994',tooth='34394a',slipper='bd6028',gib='ffbf28',race='622719',
                  link='df912c',eye='d45724',cross='ab401a',pin='212026')
    path = OUT/'zaan_gilde.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.46,-1],[0,20,-5],133,None),
             ('interior',[.48,.34,-1],[0,9,4],23,(2,-2)),
             ('section',[0,0,-1],[0,21,0],48,(2,-1)),
             ('joinery',[.78,.62,-1],[2.25,9.9,0],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<9)&(z<14)&(y<20)
        if i==2:
            return (abs(x)<10)&((z<14)|(roles=='ishi'))&(roles!='water')
        if i==3:
            keep = (x>2)&(x<3)&(abs(z)<1)&np.isin(roles,['slipper','gib','race'])
            tri[keep&(roles=='gib')] += np.sign(z[keep&(roles=='gib')])[:,None,None]*[0,1.28,.60]
            tri[keep&(roles=='slipper')] += [.18,0,0]
            tri[keep&(roles=='race')] -= [1.45,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('zaan_gilde',tri,rgb,views,filters)


if __name__=='__main__':
    main()
