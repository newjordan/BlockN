"""python -m scripts.gondar_mahlet_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gondar_mahlet import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sole='ba5123',sail='e58b42',draw='1cd1bc',mast='663027',red='c5331c',
                  reed='916038',straw='b38242',honey='a36a33',gold='ffbf30',blue='215182',green='168062')
    name = 'gondar_mahlet'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.46,.32,-1],[0,17,0],78,None),
             ('interior',[.4,.6,-1],[0,6,-11],42,None),
             ('section',[0,0,-1],[0,18,0],74,None),
             ('joinery',[.65,.54,1],[0,13.8,24],3.8,None)]

    def filters(i):
        if i==3:
            mask = (z>23)&(abs(x)<3)&(y>12)&(y<14)&np.isin(r,['sole','sail','draw'])
            tri[r=='sail',:,1] += .82
            tri[r=='draw',:,2] += 1.16
            return mask
        if i==2:
            return z>=0
        if i==1:
            return (z>-29)&(y<17)&~np.isin(r,['reed','straw','honey','rib'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
