"""python -m scripts.riga_skana_plates [--reload]"""
import sys
import numpy as np
from core.architecture.riga_skana import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='693923',red='a43b28',amber='ffbf4b',copper='258580',patina='2c726b',
                  jade='40988b',gold='ffbc39',tie='bb6230',queen='efad53',sun='ffdf33',sea='10ccbb',
                  velvet='ac2133',pipe='eedcb2',blade='884226',floor='b57a55',rib='834629',
                  birch='ffe6ba',maple='cf7435',honey='f9b85e',square='758061',sling='513326')
    name = 'riga_skana'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'amber':[1,.45,.08]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.78,.43,-1],[0,13,0],122,None),
             ('interior',[1,-.09,-.32],[-37,7,0],32,None),
             ('section',[1,0,0],[0,15,0],37,None),
             ('joinery',[.66,.52,-1],[0,17,6],6,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['tie','queen','sun','sea'])&(abs(x)<2)&((z>2)|(r=='tie'))
            tri[r=='queen',:,1] += 2
            tri[r=='sun',:,0] += 1.65
            tri[r=='sea',:,0] -= 1.65
            return mask
        if i==2:
            return (abs(x)<2.48)&(r!='square')
        if i==1:
            return (x<-22)&np.isin(r,['birch','maple','honey','rib','pipe','stage','gold','sea','bench','velvet','red','amber'])&(abs(z)<14)&(y<15)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
