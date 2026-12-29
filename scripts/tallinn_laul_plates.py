"""python -m scripts.tallinn_laul_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tallinn_laul import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(west='ae4418',east='128687',key='ffc11f',blue='1977ba',ink='1a2534',
                  snow='fff9e7',gold='ffa533',bell='ffce6a',reed='a04e23',deck='db9c66',
                  rib='cc7029',strut='ea9e41',seat='b25c29',apron='c08554',pole='d04a21')
    path = OUT/'tallinn_laul.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.21,.67,-1],[0,14,-18],202,None),
             ('interior',[.42,.41,-1],[0,16,17],46,None),
             ('section',[0,0,-1],[0,20,16],45,None),
             ('joinery',[.44,.32,-1],[0,38,16],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>2)&~((y>15)&np.isin(roles,['snow','ink','blue']))
        if i==2:
            return (abs(x)<13)&(abs(z-16)<1.49)
        if i==3:
            keep = (abs(x)<3)&(abs(z-16)<1)&np.isin(roles,['west','east','key'])
            tri[keep&(roles=='west'),:,1] += 1.34
            tri[keep&(roles=='key')] += [0,.47,-1.2]
            return keep
        return np.ones(len(x),bool)
    compare('tallinn_laul',tri,rgb,views,filters)


if __name__=='__main__':
    main()
