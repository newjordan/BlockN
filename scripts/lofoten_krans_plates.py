"""python -m scripts.lofoten_krans_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten_krans import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fjord='205374',pine='d07e36',heart='a54021',red='f23519',amber='905028',
                  drift='ffc32b',spar='683422',cod='f4cd87',tail='b66e34',twine='ffefe3')
    name = 'lofoten_krans'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.28,.83,-1],[0,12,0],100,None),
             ('interior',[-.45,.22,-1],[30,13,6],34,(2,-1)),
             ('section',[0,0,-1],[0,16,0],95,(2,0)),
             ('joinery',[.85,.46,1],[30,30,0],8,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['pine','heart','drift'])&(abs(z)<1)&(x>0)
            for role,d in [('pine',-.88),('heart',.88),('drift',3.4)]:
                tri[r==role,:,2] += d
            return keep
        if i==1:
            return (x>12)&(z<23)
        if i==2:
            return (z<6)&(r!='fjord')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
