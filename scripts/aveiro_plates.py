"""python -m scripts.aveiro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aveiro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lagoon='437682',blue='1965a0',ivory='ffeed5',gold='ffbb37',rose='b43921',
                  copper='4e9c8f',kawara='bc5736',rib='d69358',fan='8c4f31',jaw='ad5938',
                  hub='eda33f',pin='423334',stop='69b0a1',boom='d28c46',leg='834632')
    path = OUT/'aveiro.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.46,-1],[0,14,0],97,None),
             ('interior',[.09,.055,-1],[0,17,14],41,None),
             ('section',[0,0,-1],[0,15,0],70,None),
             ('joinery',[1,.38,-.72],[24,5,0],5,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            keep = (tri[:,:,2].max(1)>1)&(roles!='lagoon')
            tri[:,:,2] = np.maximum(tri[:,:,2],1)
            return keep
        if i==2:
            tri[:] = stock
            keep = (tri[:,:,2].max(1)>-1)&(tri[:,:,2].min(1)<1)
            tri[:,:,2] = np.clip(tri[:,:,2],-1,1)
            return keep
        if i==3:
            tri[:] = stock
            keep = (abs(z)<1)&(x>23)&np.isin(roles,['jaw','leg','hub','boom','stop','pin'])
            for r,d in [('jaw',.56),('leg',.56),('stop',1.25)]:
                mask = roles==r
                tri[mask,:,2] += np.sign(z[mask,None])*d
            return keep
        return np.ones(len(tri),bool)
    compare('aveiro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
