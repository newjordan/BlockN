"""python -m scripts.tsushima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tsushima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='245568',deck='bc8050',strake='4e3026',light='ffdd85',red='ec4020',
                  jade='299786',gold='f6a338',lacquer='aa281e',rim='48221c',paper='ffefcf',
                  axle='ffb233',eye='aa5832',socket='e08648',web='91522d',bolt='b32718')
    path = OUT/'tsushima.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.51,-1],[0,8,11],122,None),
             ('interior',[-.6,.22,-1],[15,3.7,39],10,(2,35)),
             ('section',[-1,.01,0],[0,7,0],41,(0,0)),
             ('joinery',[.65,.4,-1],[.4,1.9,-2],4.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return np.ones(len(tri),bool)
        if i==2:
            return (abs(x)<7)&(z<19)&(roles!='river')
        if i==3:
            keep = (abs(x)<2)&(z<0)&np.isin(roles,["axle","bolt","eye","socket","web","foot","mast"])
            tri[keep&(roles=='bolt')] += [1.15,0,0]
            tri[keep&((x>.3001)|((roles=='foot')&(x>0)))&np.isin(roles,['eye','socket','web','foot'])] += [.48,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('tsushima',tri,rgb,views,filters)


if __name__=='__main__':
    main()
