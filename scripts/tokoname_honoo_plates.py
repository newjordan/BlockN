"""python -m scripts.tokoname_honoo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokoname_honoo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rack='ed9637',guide='ab3d23',dog='ffdc43',mast='c34924',slide='ffbb48',
                  fixed='e25b24',weft='84331b',clay='b94f35',ash='803626',bank='899070',
                  ascent='d3ae73',gilt='ffcf42',masu='ebbf56',hijiki='bd3922',makito='e58a37')
    path = OUT/'tokoname_honoo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.55,-1],[0,19,-17],205,None),
             ('interior',[.72,.32,-1],[0,27,0],23,(2,-3)),
             ('section',[0,0,-1],[0,33,0],36,(2,0)),
             ('joinery',[.64,.68,-1],[0,37.45,-3.61],1.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==3:
            keep = (abs(x)<4)&(z<-3)&(y>36)&np.isin(roles,['rack','guide','dog'])
            tri[keep&(roles=='guide')] += [0,.21,0]
            tri[keep&(roles=='dog')] += [-.35,.54,0]
            return keep
        if i in (1,2):
            return (abs(x)<12.5)&(abs(z)<13)&((i==2)|(y<33))
        return np.ones(len(tri),bool)
    compare('tokoname_honoo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
