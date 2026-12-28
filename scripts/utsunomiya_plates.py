"""python -m scripts.utsunomiya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.utsunomiya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='ccac86',sun='fa4023',paper='fff0bb',indigo='233b67',blue='4780bb',
                  snow='ffffff',green='199185',pillar='bb2917',rail='d73216',edge='ffc34b',
                  cone='d77d30',pin='45495b',fork='ffbc65',sole='833824',race='412723',web='ef983c')
    path = OUT/'utsunomiya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.74,-1],[0,9,0],81,None),
             ('interior',[.45,.55,1],[0,6,0],31,None),
             ('section',[.1,.12,-1],[0,4,0],30,None),
             ('joinery',[.9,.7,1],[0,1.2,10],4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(abs(z)<13)&(roles!='court')
        if i==2:
            mask = (tri[:,:,2].min(1)<2)&(tri[:,:,2].max(1)>-2)&(abs(x)<13)&(y<4.1)
            tri[mask,:,2] = tri[mask,:,2].clip(-2,2)
            return mask & np.isin(roles,['sole','fork','pin','cone','race','chord','web','strut','boss','pivot','board'])
        if i==3:
            keep = (abs(x)<1)&(z>8)&np.isin(roles,['sole','fork','pin','cone'])
            tri[keep&(roles=='cone')] += [0,1,0]
            tri[keep&(roles=='pin')] += [0,0,1.25]
            return keep
        return np.ones(len(tri),bool)
    compare('utsunomiya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
