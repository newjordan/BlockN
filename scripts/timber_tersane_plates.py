"""python -m scripts.timber_tersane_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_tersane import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='227986',quay='928574',kawara='c35936',ridge='ffa33a',
                  arch='cd7435',capital='e3b665',rib='e4a959',strake='b4532d',
                  wale='187970',bed='c77338',jaw='1c928c',tusk='ffc23b')
    path = OUT/'timber_tersane.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.51,-1],[0,7,-2],122,None),
             ('interior',[.38,.36,-1],[0,10,5],39,(2,-6)),
             ('section',[0,0,-1],[0,10,0],36,(2,0)),
             ('joinery',[.46,.53,-1],[4.85,1.7,0],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i in (1,2):
            return (abs(x)<12)&(~np.isin(roles,['sea','board']))&(z<(17 if i==1 else 1))
        if i==3:
            keep = np.isin(roles,['bed','jaw','tusk'])&(abs(x)<8)&(abs(z)<1)
            for role,d,h in [('jaw',1.65,0),('tusk',0,2)]:
                mask = keep&(roles==role)
                tri[mask,:,0] += d*np.sign(x[mask,None])
                tri[mask,:,1] += h
            return keep&((x>0)|(roles=='bed'))
        return np.ones(len(tri),bool)
    compare('timber_tersane',tri,rgb,views,filters)


if __name__=='__main__':
    main()
