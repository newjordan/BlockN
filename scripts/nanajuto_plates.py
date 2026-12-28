"""python -m scripts.nanajuto_plates [--reload]"""
import sys
import numpy as np
from core.architecture import nanajuto
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(masu='f7dfbc',makito='b62b16',hijiki='e05829',door='983320',
                  rail='e73515',railpost='c74019',strap='392e2e',keta='842d1f',
                  kurin='ecb44b',spoke='cd963c',lotus='ffc150',hoju='ffce56',
                  heart='c5622d',drive='18c39a',bar='faab28',hanger='238781',**{'return':'df9929'},spire='725139')
    path = OUT/'nanajuto.glb'
    if '--reload' not in sys.argv:
        export(path,nanajuto.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.23,-1],[0,36,0],81,None),
             ('interior',[-.58,.38,-1],[-19,13,0],17,(2,-3)),
             ('section',[0,0,-1],[19,36,0],79,(2,0)),
             ('joinery',[.58,.45,-1],[-19,60,0],6.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            tri[roles=='bar',:,2] -= 1.45
            tri[roles=='hanger',:,0] += np.sign(x[roles=='hanger']+19)[:,None]*.72
            tri[roles=='return',:,1] -= .55
            return (x<0)&np.isin(roles,['bar','hanger','heart','return'])
        if i==1:
            return (x<0)&(tri[:,:,1].min(1)<19)&~np.isin(roles,['kawara','taruki','fascia','door','strap'])
        if i==2:
            return (x>0)&(tri[:,:,2].min(1)<2.4)
        return np.ones(len(tri),bool)
    compare('nanajuto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
