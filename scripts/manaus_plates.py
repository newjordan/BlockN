"""python -m scripts.manaus_plates [--reload]"""
import sys
import numpy as np
from core.architecture.manaus import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(azure='175589',jade='0c956d',lemon='ffce39',ivory='fff7da',gilt='fdb53e',
                  rose='e48875',glass='386479',column='fff3c9',capital='f8bd6a',frieze='da7768',
                  drape='ab1029',velvet='da2842',lantern='ffdd90',cap='318477',rib='c27738',
                  cheek='b35c32',heel='de9051',drift='ffc32e',deck='cb9054',loge='a46233')
    path = OUT/'manaus.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.44,-1],[0,18,0],59,None),
             ('interior',[.29,.35,-1],[0,8,3],46,(2,-4)),
             ('section',[-1,0,0],[0,20,0],52,(0,0)),
             ('joinery',[.35,.7,-1],[0,35.72,-3.5],2.65,None)]

    def filters(i):
        x,y,z = tri.reshape(-1,36,3).mean(1).repeat(12,axis=0).T
        if i==1:
            return (y<19)&(z>-5)&~np.isin(roles,["glass","mullion","rose","pile"])
        if i==2:
            return abs(x)<3
        if i==3:
            keep = (z<0)&(abs(x)<.66)&np.isin(roles,['drift','heel','cheek'])
            tri[keep&(roles=='drift'),:,1] += .59
            return keep
        return np.ones(len(tri),bool)
    compare('manaus',tri,rgb,views,filters)


if __name__=='__main__':
    main()
