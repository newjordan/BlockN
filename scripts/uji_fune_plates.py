"""python -m scripts.uji_fune_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji_fune import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='43868b',sole='d78343',lid='ab4723',pin='ffc343',track='373442',
                  gold='ffc343',red='c73716',plank='daa467',paper='ffe9b4',screen='bc642d',
                  lantern='ff7322',hanger='b1401b',chest='477341',kawara='355662')
    path = OUT/'uji_fune.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.85,-1],[0,11,0],122,None),
             ('interior',[-1,.36,-.54],[27,10,0],23,(0,24)),
             ('section',[0,0,-1],[0,12,0],78,(2,0)),
             ('joinery',[1,.52,-.46],[3,14.35,-3],3.95,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z)<9)&(x>19)&~np.isin(roles,['screen','kawara','taruki','fascia'])
        if i==2:
            return (abs(z)<10)|(roles=="water")
        if i==3:
            keep = (x>2)&(x<4)&(z<0)&np.isin(roles,['sole','lid','pin'])
            tri[keep&(roles=='lid')] += [0,.84,0]
            tri[keep&(roles=='pin')] += [0,.76,0]
            return keep
        return np.ones(len(tri),bool)
    compare('uji_fune',tri,rgb,views,filters)


if __name__=='__main__':
    main()
