"""python -m scripts.nagoya_audience_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_audience import members, leaf
from .inuyama_dolls_plates import animate
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    count = len(list(leaf()))
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='kamoi':
                groups.append((i+1,count,None,None))
            yield role,m
    export(path,stream)
    animate(path,groups,slide=2.76)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jamb='b34420',shikii='c87536',kamoi='bf6432',shoe='1a657a',guide='195467',
                  foil='ffcb62',sun='e03e16',pine='156452',ink='30221a',lacquer='352633',
                  mat='dfd59a',border='255049',azure='186077',gilt='ffd246',cove='bf4820',rib='491728')
    path = OUT/'nagoya_audience.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.54,.56,-1],[0,6,0],149,None),
             ('interior',[.23,-.32,-1],[0,4,-.5],16,None),
             ('section',[.04,.04,-1],[0,8,0],32,None),
             ('joinery',[-.65,.62,-1],[-.35,1,-9],1.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<6.2)&(z>-2.79)&(z<3.21)&(y<7)&(y>1)&(roles!="beam")
        if i==2:
            return (abs(x)<15)&(z>-.4)&(z<3.4)
        if i==3:
            keep = (abs(x)<3)&(abs(z+9)<.3)&np.isin(roles,['shoe','jamb','shikii'])
            keep &= (roles=="jamb") | (tri[:,:,0].min(1)<0)
            tri[roles=='shoe'] += [0,.32,0]
            tri[roles=='jamb'] += [.25,0,.42]
            return keep&(tri[:,:,0].max(1)<=.201)
        return np.ones(len(x),bool)
    compare('nagoya_audience',tri,rgb,views,filters)


if __name__=='__main__':
    main()
