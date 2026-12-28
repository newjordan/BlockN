"""python -m scripts.hakone_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakone import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth="948269",boom="bf4221",bearing="c28149",ballast="386567",axle="ffbf28",bolt="ffd452",pale="99613d")
    path = OUT/'hakone.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.54,1],[0,8,0],83,None),
             ('interior',[.44,.44,1],[0,4,24],23,None),
             ('section',[0,0,1],[0,8,24],26,None),
             ('joinery',[.48,.52,1],[-3,2.35,24],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>16)&(y<9.25)&(abs(x)<11)&(roles!='earth')
        if i==2:
            return (z>16)&(z<24.5)&(roles!='earth')
        if i==3:
            keep = (z>20)&np.isin(roles,['bearing','axle','bolt','boom','ballast'])
            tri[keep&(roles=='bearing')&(z>24)] += [0,0,.68]
            tri[keep&(roles=='bearing')&(z<24)] -= [0,0,.68]
            tri[keep&np.isin(roles,['axle','bolt'])] += [0,0,1.62]
            return keep
        return np.ones(len(tri),bool)
    compare('hakone',tri,rgb,views,filters)


if __name__=='__main__':
    main()
