"""python -m scripts.rjukan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rjukan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mast='a74725',brace='dd8a43',raker='b77138',ledger='762f1e',
                  rock='495460',stave='cd813f',feather='ffce36',sleeve='a5381d',hoop='243140')
    path = OUT/'rjukan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1.55,.52,1],[0,-21,0],113,None),
             ('interior',[1,.28,.48],[3,1,2],17,None),
             ('section',[-1,0,0],[3,-6,0],25,(0,3.01)),
             ('joinery',[.42,.65,1],[3,4.45,3],3.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].max(1)<6.001)&(x>-18)&((tri[:,:,1].max(1)<2.38)|(z<0))
        if i==3:
            keep = (abs(tri[:,:,2]-3).max(1)<.27)&(y>3.6)&(abs(x-3)<2.99)&np.isin(roles,['stave','feather','sleeve'])
            tri[keep&(roles=='feather')] += [0,.43,0]
            tri[keep&(roles=='sleeve')] += [0,.9,0]
            return keep
        return np.ones(len(tri),bool)
    compare('rjukan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
