"""python -m scripts.kazemi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kazemi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crag='726358',terrace='ae9675',ravine='286579',socket='ce692d',butterfly='ffcc42',
                  journal='553535',cedar='b94122',batten='e69943',walk='db9f59',windbrace='b75829',mast='913d24')
    path = OUT/'kazemi.glb'
    if '--reload' not in sys.argv:
        export(path,kazemi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.4,-1],[0,6,0],138,None),
             ('interior',[1,.49,-.58],[0,2,0],15,None),
             ('section',[0,0,-1],[0,-5,0],67,(2,0)),
             ('joinery',[.48,.82,-1],[3,.32,-3],1.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<11)&(tri[:,:,1].max(1)<=3.801)&((z>-1.9)|(y<=0))
        if i==3:
            keep = (abs(x-3)<.5)&(z<0)&(y<1)&np.isin(roles,['socket','butterfly','journal'])
            mask = roles=='socket'
            tri[mask,:,2] += np.where(tri[mask,:,2].max(1,keepdims=True)>-2.999,1,-1)*.23
            tri[roles=='butterfly',:,1] += .24
            tri[roles=='journal',:,1] += .43
            return keep
        return np.ones(len(tri),bool)
    compare('kazemi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
