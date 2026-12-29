"""python -m scripts.awa_ren_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_ren import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='c2391d',hijiki='dd7333',finger='ed9d46',root='b7552b',
                  pin='533223',button='ffbf32',draw='ec3915',bolster='ca813a',tenon='98522e',
                  mat='207274',paper='ee3418',gold='ffca42',rib='637995',dance='dca468',
                  stringer='bb6325',heel='d48a40',anchor='883e23',bench='eda956')
    path = OUT/'awa_ren.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.81,-1],[0,12,0],137,None),
             ('interior',[-1,.7,-.64],[43,8,0],36,None),
             ('section',[0,0,-1],[42,12,0],30,None),
             ('joinery',[-.48,.38,-1],[44,6.6,0],6.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>35)&(abs(z)<14)&(y<18)&~np.isin(roles,['paper','cord','gold','pole'])
        if i==2:
            return (x>30)&(tri[:,:,2].min(1)<.9)&(tri[:,:,2].max(1)>-.9)
        if i==3:
            keep = (x>41)&(abs(z)<1)&np.isin(roles,['root','finger','pin','button','draw','bolster','tenon','heel'])
            tri[keep&(roles=='finger')] += [-.47,.55,0]
            tri[keep&(roles=='heel')] += [-.47,.55,0]
            tri[keep&(roles=='root')] += [.6,0,0]
            tri[keep&(roles=='draw')] -= [0,0,1.04]
            tri[keep&(roles=='bolster')] += [0,.2,0]
            return keep
        return np.ones(len(x),bool)
    compare('awa_ren',tri,rgb,views,filters)


if __name__=='__main__':
    main()
