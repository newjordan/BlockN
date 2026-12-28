"""python -m scripts.tsugaru_plates [--reload]"""
import sys
from math import pi, tan
import numpy as np
from core.architecture.tsugaru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='e9eff9',indigo='243555',flame='de391b',amber='ffbb42',
                  rising='d17a36',falling='ad3519',peg='ffdc37',fan='d69447',
                  arch='862f20',rim='52232b',hashira='b53617',board='bc8547')
    path = OUT/'tsugaru.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    h = 12+1/tan(pi/30)
    views = [('exterior',[.52,.56,-1],[0,7,0],90,None),
             ('interior',[.27,-.63,-1],[0,16,9],29,(2,-1)),
             ('section',[0,0,-1],[0,10,0],61,(2,.38)),
             ('joinery',[.45,1,-.6],[0,h+.55,0],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<11)&(y>0)
        if i==3:
            keep = (abs(x)<1.05)&(y>h-.1)&(((roles=='rising')&(abs(z-.8*x)<.3))|
                    ((roles=='falling')&(abs(z+.8*x)<.3))|((roles=='peg')&(abs(z)<.1)))
            tri[keep&(roles=='falling')] += [0,.4,0]
            tri[keep&(roles=='peg')] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('tsugaru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
