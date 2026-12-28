"""python -m scripts.nishijin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nishijin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(indigo='27508c',silk='ffca53',brocade='bb2526',cotter='ffb92f',
                  jamb='9e311b',shaft='e69747',pedal='c56b34',heddle='fdf0c3',
                  bridle='e8ba64',shuttle='f54827',paper='fff1ce',plinth='867966',
                  roller='aa4a1e',gilt='edb947',finial='eca733')
    path = OUT/'nishijin.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.48,-1],[0,14,0],81,None),
             ('interior',[.74,.48,-1],[0,2.65,0],5.7,None),
             ('section',[0,0,-1],[0,10,0],42,(2,0)),
             ('joinery',[.65,.72,-1],[.91,2.93,-.13],.82,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<4.1)&((roles=='board')|((abs(x)<1.6)&(abs(z)<1.9)))
        if i==3:
            keep = np.isin(roles,['jamb','shaft','cotter'])&(abs(x)<1.1)&(z<0)&(z>-.3)&(y>2.3)&(y<3.3)
            tri[roles=='cotter',:,1] += .21
            tri[roles=='jamb',:,0] -= .24
            return keep
        return np.ones(len(tri),bool)
    compare('nishijin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
