"""python -m scripts.roros_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roros import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lever="d56e28",journal="1d8d92",socket="40afa1",bolt="ffcf21",pivot="ffbe26",red="a43522",arc="58291b",shake="755044",slate="384556",copper="398882",wheel="23232a",bin="d78840",yard="cec5b4",kiln="63504a",fire="ff7615",brace="b06a39")
    path = OUT/"roros.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.66,.46,-1],[-7,11,0],91,None),
             ('interior',[-.7,.55,-1],[-16,9,0],11,None),
             ('section',[-1,0,0],[12,17,0],40,None),
             ('joinery',[.34,.5,1],[-16,9.35,1.6],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((roles!="rail")|(abs(z)<2))&(abs(x+16)<6)&(abs(z)<3.3)&(y<12)&~np.isin(roles,['shake','yard','post','brace','rafter'])
        if i==2:
            return (abs(z)<7.5)&(tri[:,:,0].max(1)>14)&(tri[:,:,0].min(1)<20)
        if i==3:
            keep = (abs(x+16)<4)&(z>0)&np.isin(roles,['lever','journal','bolt','arc','socket','pivot'])
            tri[keep&(roles=='lever')] -= [0,0,.8]
            tri[keep&np.isin(roles,['bolt','pivot'])] += [0,0,1.1]
            return keep
        return np.ones(len(tri),bool)
    compare('roros',tri,rgb,views,filters)


if __name__=='__main__':
    main()
