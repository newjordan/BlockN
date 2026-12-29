"""python -m scripts.tokushima_fly_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokushima_fly import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mat='e9c984',yard='938577',sun='f34017',sky='ffcf7a',pine='267069',
                  indigo='254981',foam='fff9ec',cord='947257',bridge='bc3417',bolt="ffcd60",head="ffcd60",jaw='db7336',
                  sheave='be431b',hanger='ebb772',gudgeon='592c22',line='ffd361',wrap='ffd361',
                  lantern='ff4d22',noren='961c26',gold='ffbe43',makito='c84324',weight='434757')
    path = OUT/'tokushima_fly.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.54,-1],[0,12,-10],108,None),
             ('interior',[.28,.23,-1],[28,10,0],32,(2,-3.7)),
             ('section',[0,0,-1],[0,18,0],44,(2,-.1)),
             ('joinery',[.76,.45,-1],[35,20.2,-3],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-28)<13)&(y<22)&~np.isin(roles,["masu","hijiki","makito"])
        if i==2:
            return abs(x)<14
        if i==3:
            keep = (abs(x-35)<2)&(abs(z+3)<1)&np.isin(roles,['jaw','hanger','sheave','gudgeon','bolt','head'])
            pins = keep&np.isin(roles,["bolt","head"])
            tri[pins, :, 0] += np.sign(x[pins]-35)[:,None]
            tri[keep&(roles=='jaw')] -= [0,.66,0]
            tri[keep&(roles=='hanger')] += [0,.58,0]
            tri[keep&(roles=='gudgeon')] -= [0,0,1.1]
            return keep
        return np.ones(len(tri),bool)
    compare('tokushima_fly',tri,rgb,views,filters)


if __name__=='__main__':
    main()
