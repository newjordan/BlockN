"""python -m scripts.chiloe_tide_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_tide import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='578499',trim='fff0cf',teal='358884',red='bb482a',ochre='e39736',
                  slate='37526a',blue='487490',glass='9ad5ed',louvre='f4b857',cross='ffc534',
                  lining='dea364',draw='ffc434',crown='348786',futtock='c5572d',capital='ba5828')
    path = OUT/'chiloe_tide.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.63,.49,1],[0,19,3],84,None),
             ('interior',[.12,.09,1],[0,11,22],21,None),
             ('section',[0,0,1],[0,10,20],24,None),
             ('joinery',[.44,.62,1],[0,17.5,20],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>0)&(z<28.4)&(abs(x)<6.5)&~np.isin(roles,['blue','slate','sea','principal','purlin','ridge'])
        if i==2:
            return (abs(z-20)<2.1)&(abs(x)<8.1)
        if i==3:
            keep = (abs(z-20)<.6)&np.isin(roles,['draw','crown','futtock'])
            tri[keep&(roles=='draw')] += [0,0,1.3]
            tri[keep&(roles=='crown')] += [.26,.63,0]
            return keep
        return np.ones(len(tri),bool)
    compare('chiloe_tide',tri,rgb,views,filters)


if __name__=='__main__':
    main()
