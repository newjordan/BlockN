"""python -m scripts.daigokuden_plates [--reload]"""
import sys
import numpy as np
from core.architecture.daigokuden import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(terrace='c3b7a3',flight='ece2ce',dragon='458887',gold='ffbc35',
                  cheek='bd4024',panel='a73621',hashira='c43a23',brocade='398785',
                  fringe='ec692d',dais='962622',lacquer='ab271c',seat='763945',
                  fork='d77834',tongue='ffc776',ear='ffc776',crown='ffc776',
                  lock='2c7778',root='9d4824',nose='9d4824',hoop='374255')
    path = OUT/'daigokuden.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.56,-1],[0,8,0],155,None),
             ('interior',[.24,.36,-1],[0,5,1],15,(2,-8)),
             ('section',[0,0,-1],[0,16,0],59,(2,0)),
             ('joinery',[1,.65,.67],[0,6.45,5],2.8,None)]

    def filters(i):
        if i==3:
            c,s = np.cos(np.pi/8),np.sin(np.pi/8)
            tri[:] = (tri-[0,0,1]) @ [[c,0,s],[0,1,0],[-s,0,c]] + [0,0,1]
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,'fork tongue ear crown lock root nose lacquer'.split()) & (abs(x)<.7) & (z>1)
            tri[roles=='lock',:,0] += .84
            tri[roles=='fork',:,0] += .31*np.sign(x[roles=='fork',None])
            tri[roles=='nose',:,2] += .23
            return keep
        return np.ones(len(tri),bool)
    compare('daigokuden',tri,rgb,views,filters)


if __name__=='__main__':
    main()
