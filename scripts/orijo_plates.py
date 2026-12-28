"""python -m scripts.orijo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.orijo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(pale='ebdcc2',coping='364354',river='427684',crag='736653',bailey='bfa982',plank='dbab70',
                  parapet='c33414',diagonal='d58e46',heel='ae3218',liner='ffd470',
                  tenon='b47a45',washer='994119',cotter='ffbf19',bearing='ecc065',bolster='673723')
    path = OUT/'orijo.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.42,.35,-1],[0,9,13],227,None),
             ('interior',[.52,.34,-1],[0,20,21],53,(2,21)),
             ('section',[0,0,-1],[38,4,0],57,(2,0)),
             ('joinery',[.84,.52,-1],[-54,0,-3.75],3.95,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<21)&(y>2)
        if i==2:
            return (z<6)|np.isin(roles,["crag","bailey","river"])
        if i==3:
            offsets = dict(heel=.35,liner=.35,tenon=0,bolster=-.35,bearing=-.35,
                           washer=-.78,cotter=-1.22)
            mask = (abs(x+54)<.5)&(z<0)&np.isin(roles,list(offsets))
            for role,d in offsets.items():
                tri[roles==role,:,2] += d
            return mask
        return np.ones(len(tri),bool)
    compare('orijo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
