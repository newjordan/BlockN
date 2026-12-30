"""python -m scripts.kanazawa_shimo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_shimo import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(ice='93b4c9',snow='ffffff',pine='18584a',red='c43519',straw='e8b054',
                  gold='ffbf28',jaw='cf3614',shaft='352131',bearing='ce601c',drum='e39448',
                  rim='ffd549',lever='c32d1c',stop='266970',fall='ffe078',rail='aa4518')
    export_rig(path,fixed,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'kanazawa_shimo.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.54,-1],[20,9,-13],162,None),
             ('interior',[.68,.36,-1],[20,5,-18],21,(2,-20)),
             ('section',[.1,.08,-1],[20,11,-47],24,None),
             ('joinery',[-1,.48,-.68],[20,20.7,-47],4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z+18)<5.1)&(y<10.4)&~np.isin(roles,["ice","kawara"])
        if i==2:
            return (abs(x-20)<7)&(z>-47.95)&(z<-40)
        if i==3:
            keep = (abs(x-20)<2)&(abs(z+47)<2)&(y>19.7)&~np.isin(roles,['mast','fall'])
            for role,d in [('bearing',.45),('stop',.64),('lever',.64)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+47)
            return keep
        return np.ones(len(x),bool)
    compare('kanazawa_shimo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
