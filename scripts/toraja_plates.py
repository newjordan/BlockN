"""python -m scripts.toraja_plates [--reload]"""
import sys
import numpy as np
from core.architecture import toraja
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(reed='926143',straw='b4804c',horn='fff1c4',ochre='ffa522',lacquer='d63419',
                  panel='432222',cross='c25b34',long='e5a558',lock='48bbaa',pile='462924')
    path = OUT/'toraja.glb'
    if '--reload' not in sys.argv:
        export(path,toraja.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.72,.47,-1],[0,11,6],81,None),
             ('interior',[.65,.42,-1],[0,9,21],29,None),
             ('section',[-1,0,0],[0,14,21],39,(0,0)),
             ('joinery',[.6,.68,-1],[-4.96,4.2,11.08],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<8)&(tri[:,:,2].min(1)>14)&(z<32)&(x<4)&~np.isin(roles,["reed","straw","ridge","nuki","purlin","rafter"])
        if i==2:
            return (x>=0)&(x<8)&(z>2)
        if i==3:
            keep = (abs(x)<8)&(z>3)&np.isin(roles,['cross','long','lock'])
            tri[keep&(roles=='long'),:,1] += .85
            tri[keep&(roles=='lock'),:,1] += 1.85
            return keep
        return np.ones(len(tri),bool)
    compare('toraja',tri,rgb,views,filters)


if __name__=='__main__':
    main()
