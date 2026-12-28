"""python -m scripts.naha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.naha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(sea="398e96", kawara="b94b27", roll="ef9363", canopy="bd4926",
                  masu="f9b945", hijiki="bf3421", makito="f2ebd4", belt="c63219",
                  jamb="b73120", hashira="ab3618", strake="da9054", frame="efa754",
                  wale="b61e10", crest="ffc23a", fork="bf4822", drive="ffbb24",
                  heel="e68847", bearer="ab763d", runner="c27743", keel="662d20")
    path = OUT/'naha.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[.54,.46,-1],[0,10,-6],65,None),
             ('interior',[.38,.85,-1],[5,3,-1],22,(2,-7)),
             ('section',[0,.03,-1],[0,13,0],34,(2,0)),
             ('joinery',[.48,.55,-1],[6,1.55,-1],3.6,None)]

    def filters(i):
        if i==1:
            return tri[:,:,1].max(1)<9
        if i==3:
            for r,h in [('fork',.54),('drive',.28)]:
                tri[roles==r,:,1] += h
            return (np.isin(roles,['bearer','heel','drive','fork']) &
                    (abs(tri[:,:,2].mean(1)+1)<.5) & (tri[:,:,0].mean(1)>0))
        return np.ones(len(tri),bool)
    compare('naha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
