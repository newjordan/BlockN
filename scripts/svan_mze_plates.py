"""python -m scripts.svan_mze_plates [--reload]"""
import sys
import numpy as np
from core.architecture.svan_mze import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bed='d87d39',caprail='ac4827',butterfly='1db5ac',tar='373343',
                  slate='625965',blue='47495b',mast='692f21',ochre='ffae45',log='a95029',
                  bark='c07039',sun='ffca56',bench='e28b42',lattice='eba551',hearth='625364')
    name = 'svan_mze'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.46,.48,-1],[0,11,0],105,None),
             ('interior',[.55,.44,-1],[0,5,3],31,None),
             ('section',[0,0,-1],[0,14,0],35,None),
             ('joinery',[1,.83,-1],[12.5,9.85,-12.5],4,None)]

    def filters(i):
        if i==3:
            mask = (abs(x)<15)&(abs(z)<15)&(tri[:,:,1].min(1)<9.64)&np.isin(r,['bed','caprail','butterfly'])
            tri[r=='caprail',:,1] += .53
            tri[r=='butterfly',:,1] += 1.65
            return mask
        if i==2:
            return (z>=0)&(abs(x)<15)
        if i==1:
            return (abs(x)<15)&(z>-11)&(y<8.75)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
