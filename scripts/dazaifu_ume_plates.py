"""python -m scripts.dazaifu_ume_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dazaifu_ume import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold="ffbc44",gilt="f3a736",scarlet="c62e1a",paper="ff9282",pond="498796",blade="d08039",taruki="bf4429",lacquer="9f2419",makito="eeaf60")
    path = OUT/'dazaifu_ume.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.83,-1],[0,10,0],94,None),
             ('interior',[.26,.4,-1],[0,6,29],26,(2,23)),
             ('section',[1,0,0],[0,17,0],86,(0,0)),
             ('joinery',[.45,1,-1],[4.36,12.65,35],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>17)&(y<=12)&~np.isin(roles,["pond","fascia","taruki","ridge","kawara"])
        if i==2:
            return (x>-5)&(x<13)&(roles!='pond')
        if i==3:
            keep = (roles=='blade')&(z>29)&(x>-8)
            tri[keep & np.all(np.isclose(abs(tri[:,:,2]-35),.4),axis=1)] += [0,2.3,0]
            return keep
        return np.ones(len(tri),bool)
    compare('dazaifu_ume',tri,rgb,views,filters)


if __name__=='__main__':
    main()
