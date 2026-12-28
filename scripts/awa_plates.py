"""python -m scripts.awa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='ba9980',gold='ffcd40',scarlet='ef3520',paper='fff6ca',amber='ff9626',
                  column='ae291c',pan='b56331',lid='edb662',cotter='cf341b',journal='494144',
                  picket='db722e',rail='972619',web='ffc458',iron='342825',deck='ba7944')
    path = OUT/'awa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.66,.52,-1],[0,15,0],82,None),
             ('interior',[.36,.24,-1],[0,10,-4],27,(2,-12)),
             ('section',[.18,.1,-1],[0,18,0],46,(2,-4)),
             ('joinery',[-1,.7,-.68],[2.7,2.35,-3],3.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<10)&(y<24)&(abs(x)<14)
        if i==2:
            mask = (tri[:,:,2].min(1)<4)&(tri[:,:,2].max(1)>-4)
            tri[mask,:,2] = tri[mask,:,2].clip(-4,4)
            return mask
        if i==3:
            keep = (x>1)&(abs(z+3)<1)&np.isin(roles,['pan','lid','cotter'])
            tri[keep&(roles=='lid')] += [0,.84,0]
            tri[keep&(roles=='cotter')] += [-.99,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('awa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
