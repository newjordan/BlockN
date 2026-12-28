"""python -m scripts.makale_plates [--reload]"""
import sys
import numpy as np
from core.architecture.makale import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(trunk="863622",fork="e57b27",tongue="f1c165",bolt="362628",
                  ivory="ffda8c",tip="37252a",reed="694632",straw="9f6a40",
                  lacquer="df3117",ochre="ffbc39",court="857761",deck="b17b52",
                  panel="55261e",rake="bd4621",king="a13c1b",ridge="31232b")
    path = OUT/'makale.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.61,-1],[0,12,12],136,None),
             ('interior',[.34,.23,-1],[0,17,57],24,None),
             ('section',[0,0,-1],[0,14,56],32,None),
             ('joinery',[.45,.78,-1],[0,9,38],7.3,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        tri[:] = stock
        if i in (1,2):
            a,b = (49,70) if i==1 else (54.7,57.3)
            keep = (tri[:,:,2].max(1)>a)&(tri[:,:,2].min(1)<b)
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            return (keep | (np.isin(roles,["runner","deck"]) & (abs(z-56)<24))) & (abs(x)<11)
        if i==3:
            local = (abs(x)<2)&(abs(z-38)<1.2)
            keep = local & (roles=='trunk')
            for role,axis,d in [('fork',0,-1.6),('tongue',0,1.6),('bolt',2,-1.8)]:
                mask = local & (roles==role)&(abs(y-9)<.5)
                tri[mask,:,axis] += d
                keep |= mask
            tri[:,:,1] = np.clip(tri[:,:,1],7.7,10.3)
            return keep
        return np.ones(len(tri),bool)
    compare('makale',tri,rgb,views,filters)


if __name__=='__main__':
    main()
