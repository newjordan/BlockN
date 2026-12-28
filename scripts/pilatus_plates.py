"""python -m scripts.pilatus_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pilatus import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='edf6ff',ice='c2d6ee',bed='737c8b',stripe='b82e18',larch='e29046',
                  jaw='db7024',spine='ebbf75',pack='cf3921',abutment='523431',track='444453',
                  strut='e3a24a',brace='da7826',rafter='b45223',pale='edb363')
    path = OUT/'pilatus.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.7,-.61],[17,16,0],122,None),
             ('interior',[-.28,.25,-1],[0,6,0],21,None),
             ('section',[0,0,-1],[7,10,0],33,None),
             ('joinery',[-.72,.52,-1],[12.35,13.7,1],5.6,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        tri[:] = stock
        if i in (1,2):
            a,b = (-4.3,9) if i==1 else (-.25,2.5)
            keep = (tri[:,:,2].max(1)>a)&(tri[:,:,2].min(1)<b)&(x<(9 if i==1 else 23))
            # Remap endpoints of continuous stock to retain the end faces.
            long = np.isin(roles,['plate','deck','track','bed'])
            keep |= long & (x<(9 if i==1 else 23))
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            return keep
        if i==3:
            local = (abs(x-13)<3)&(abs(z-1)<.5)
            tri[local & (roles=='jaw'),:,1] += 1.15
            tri[local & (roles=='pack'),:,2] -= 1.25
            packs = local & (roles=='pack')
            centers = x[packs].reshape(-1,12).mean(1)
            tri[packs,:,0] += .5*np.repeat(centers-11.125,12)[:,None]
            return local & np.isin(roles,['jaw','spine','pack','abutment'])
        return np.ones(len(tri),bool)
    compare('pilatus',tri,rgb,views,filters)


if __name__=='__main__':
    main()
