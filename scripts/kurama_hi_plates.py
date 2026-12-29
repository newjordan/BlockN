"""python -m scripts.kurama_hi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kurama_hi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cedar='ce7732',drive='713626',journal='ffc166',yoke='bc3518',tip='803921',
                  linch='ffd441',flame='ff5716',reed='ffa432',hoop='502327',noren='962532',
                  hashira='bb3717',makito='df5223',lantern='ffad2a',apron='a79579')
    path = OUT/'kurama_hi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.64,-1],[0,20,80],153,None),
             ('interior',[.44,.27,-1],[17,4,7],23,(2,4)),
             ('section',[0,0,-1],[0,6,47],60,(2,41.99)),
             ('joinery',[1,.54,-.74],[5,2.6,2],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>7)&(z<14)&(y<7.51)&~np.isin(roles,['taruki','fascia','kawara'])
        if i==2:
            return (z<60)&(z>40)
        if i==3:
            keep = (abs(x-5)<2)&(z<11)&np.isin(roles,['cedar','yoke','drive','journal','tip','linch'])
            for r,d in [('yoke',.62),('journal',.12),('tip',1),('linch',1)]:
                k = keep&(roles==r)
                tri[k,:,0] += d*np.sign(x[k]-5)[:,None]
            tri[keep&(roles=='linch')] += [0,.44,.76]
            return keep
        return np.ones(len(tri),bool)
    compare('kurama_hi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
