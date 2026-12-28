"""python -m scripts.seoul_yong_plates [--reload]"""
import sys
import numpy as np
from core.architecture import seoul_yong
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column='ae3824',paper='e7d9b3',lattice='286956',roll='293747',
                  salmi='14786e',arm='ce402c',shoe='305e71',ear='e9aa43',gold='ffc04a',
                  throne='d5261b',dais='b84825',beam='aa3526',purlin='248170',rafter='429273')
    COLORS.update(ring="148271",tail="ce361b",lock="ffbd35",scale="ffab16",sky="183d63",
                  flame="f86421",pearl="fffbcc",carrier="a7321f",sling="25846d",court="b4a694")
    path = OUT/'seoul_yong.glb'
    if '--reload' not in sys.argv:
        export(path,seoul_yong.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.27,.72,-1],[0,6,-9],119,None),
             ('interior',[.06,-1,-.22],[0,13,0],9.8,None),
             ('section',[0,0,-1],[0,13,0],54,(2,0)),
             ('joinery',[.59,.66,-1],[0,13.44,-3.25],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y>12)&(abs(x)<6)&(abs(z)<5)
        if i==3:
            keep = ((tri[:,:,1].min(1)<13.249)|((roles=="tail")&(y<13.251)))&(z<0)&(abs(x)<-.414214*z)&np.isin(roles,['ring','tail','lock'])
            tri[keep&(roles=='tail')] += [0,.48,0]
            tri[keep&(roles=='lock')] += [0,1.31,0]
            return keep
        return np.ones(len(tri),bool)
    compare('seoul_yong',tri,rgb,views,filters)


if __name__=='__main__':
    main()
