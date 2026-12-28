"""python -m scripts.yakushi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import yakushi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(root='c55628',trunk='e19e57',crown='af593a',drive='ffcc28',veranda='c9391c',
                  masu='f7dfbc',makito='b62b16',hijiki='e05829',door='983320',
                  rail='e73515',railpost='c74019',strap='392e2e',keta='842d1f',
                  kurin='428a75',spoke='457966',lotus='ffc150',hoju='ffce56',
                  pin='ffe072',saddle='a83c1f',heartpost='71392a',spire='725139')
    path = OUT/'yakushi.glb'
    if '--reload' not in sys.argv:
        export(path,yakushi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.31,-1],[0,17,0],58,None),
             ('interior',[-.6,.47,-1],[16,11,0],14,(2,-2.8)),
             ('section',[0,0,-1],[16,19,0],43,(2,-.83)),
             ('joinery',[.65,.32,-1],[16,12,-.45],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>5)&((tri[:,:,1].max(1)<15)|(roles=="trunk"))&~np.isin(roles,['kawara','taruki','fascia','porch'])
        if i==2:
            return x>4
        if i==3:
            tri[roles=='drive',:,2] -= 1.65
            tri[roles=='trunk',:,1] += .52
            return (x>5)&np.isin(roles,['drive','root','trunk'])
        return np.ones(len(tri),bool)
    compare('yakushi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
