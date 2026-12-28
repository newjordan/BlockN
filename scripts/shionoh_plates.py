"""python -m scripts.shionoh_plates [--reload]"""
import sys
import numpy as np
from core.architecture import shionoh
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='ffc345',deck='ca8951',mat='e5cc89',bark='553939',pine='37755b',
                  guide='a32c19',fork='ad5522',cheek='db914d',handrail='ee491b',
                  hashira='d2371c',newel='c72d11',tier='d13921',walk='ecc176')
    path = OUT/'shionoh.glb'
    if '--reload' not in sys.argv:
        export(path,shionoh.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.28,.76,-1],[0,3,0],114,None),
             ('interior',[.45,.33,-1],[0,5,-6],23,(2,-14)),
             ('section',[-1,0,0],[0,5,0],56,(0,0)),
             ('joinery',[.88,.85,-1],[14.5,-.15,-18],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(z<5)&(y<10)&~np.isin(roles,["kawara","taruki","fascia"])
        if i==2:
            return abs(x)<13
        if i==3:
            keep = (x>2)&(x<16)&(abs(z+18)<2)&np.isin(roles,['fork','cheek','kusabi'])
            tri[keep&(roles=='fork'),:,2] += .38*np.sign(z[keep&(roles=='fork')]+18)[:,None]
            tri[keep&(roles=='cheek'),:,1] += .72
            tri[keep&(roles=='kusabi'),:,2] += .88*np.sign(z[keep&(roles=='kusabi')]+18)[:,None]
            return keep
        return np.ones(len(tri),bool)
    compare('shionoh',tri,rgb,views,filters)


if __name__=='__main__':
    main()
