"""python -m scripts.tongyeong_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tongyeong import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='af291b',paper='fff1cb',plate='198576',hijiki='239476',
                  cheek='ba4124',crown='227769',bow='ffb426',stud='ffbf30',hide='ffdeab',
                  masu='f59434',rail='dc3419',picket='ac3018',makito='347369',
                  base='928e80',court='c6b797',stave='bb2315',tie='167460')
    path = OUT/'tongyeong.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.52,-1],[0,9,10],108,None),
             ('interior',[.65,.25,-1],[26,3,-14],15,None),
             ('section',[-1,0,0],[26,14,10],35,(0,26.01)),
             ('joinery',[.48,.33,-1],[26,2.68,-15],6.3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x-26)<10)&(abs(z+14)<10)&(y<7.99)&(z>-21)
        if i==2:
            return (abs(x-26)<12)&(abs(z-10)<12)
        if i==3:
            keep = (abs(x-26)<3)&(y<6)&(z<-14)&np.isin(roles,['cheek','crown','bow','foot'])
            tri[keep&(roles=='bow')] += [0,0,-.94]
            return keep
        return np.ones(len(tri),bool)
    compare('tongyeong',tri,rgb,views,filters)


if __name__=='__main__':
    main()
