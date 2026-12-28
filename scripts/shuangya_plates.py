"""python -m scripts.shuangya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shuangya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(rock='62564d', jaw='948678', lip='ad9b85', stop='877964',
                  column='ce3720', silk='ffdda2', rail='d44419', dog='ffc12b',
                  needle='ae4921', stupa='f4b132', finial='ffbe33', kawara='28736c',
                  dou='43b1aa', gong='ffa322', plate='cf371c', panel='ac2d19')
    path = OUT/'shuangya.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.84,.38,-1],[0,24,0],61,None),
             ('interior',[.5,.32,-1],[0,25,-7],22,(2,-10)),
             ('section',[-1,0,0],[0,25,0],54,(0,.99)),
             ('joinery',[-.8,.67,-1],[1,21.2,0],7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>21.6)&(y<28.3)&(z<0)&(x<12)&(roles!="ishi")
        if i==2:
            return (x>=0)&(x<=2)&(roles!="landingpost")
        if i==3:
            tri[roles=='dog',:,0] -= 1.45
            return (x>=0)&(x<=2)&(roles!="landingpost")&(abs(y-21.2)<1)&np.isin(roles,['needle','dog','jaw'])&((x>1)|(roles!='jaw'))
        return np.ones(len(tri),bool)
    compare('shuangya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
