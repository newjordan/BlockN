"""python -m scripts.tongyeong_buk_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tongyeong_buk import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea="527c90",red="b62e21",scarlet="ef4926",blue="1462ad",jade="178768",stud="ffbf33",lace="ffce79",hide="ffedbe",left="b76025",right="eb9743",wedge="ffc327",masu="1a987b",makito="289e8f",hijiki="ea5931")
    path = OUT/'tongyeong_buk.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.37,.42,-1],[0,17,0],172,None),
             ('interior',[.46,.3,-1],[0,4,12],24,None),
             ('section',[1,0,0],[0,24,12],54,None),
             ('joinery',[.58,.84,-1],[0,5,12],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<12.5)&(y<8.55)&(y>.7)&((z>8)|(roles=="board"))
        if i==2:
            return (abs(x)<1.9)&(abs(z-12)<16)
        if i==3:
            keep = (abs(x)<2)&(abs(z-12)<2)&(y>5.4)&(y<6)&np.isin(roles,['left','right','wedge'])
            tri[keep&(roles=='wedge')] += [0,.65,0]
            return keep
        return np.ones(len(x),bool)
    compare('tongyeong_buk',tri,rgb,views,filters)


if __name__=='__main__':
    main()
