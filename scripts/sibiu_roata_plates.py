"""python -m scripts.sibiu_roata_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sibiu_roata import members, hub
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay='bb4526',ember='ed6933',gold='ffbf32',glass='9cfaff',copper='197b78',
                  oak='763a21',nave='209c93',spoke='da6522',draw='ffd737',rim='ad4922',
                  iron='304251',ray='ffcb62',felloe='c05b22',rail='e49246',king='dc9334')
    path = OUT/'sibiu_roata.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'glass':[.3,.74,.86]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.43,-1],[0,17,0],105,None),
             ('interior',[.22,.56,-1],[-25,4,-25],31,None),
             ('section',[0,0,-1],[0,25,0],57,None),
             ('joinery',[.85,.78,-1],[0,24.2,2.3],4.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            court = (abs(x+25)<14)&(abs(z+25)<14)
            floor = np.isin(roles,['board','ishi'])
            roof = np.isin(roles,['rafter','clay','ember','gold','copper','king'])
            frame = (z>-29)&(tri[:,:,1].max(1)<=10.01)&~roof
            return court&(floor|frame|np.isin(roles,['spoke','nave','draw']))
        if i==2:
            return (abs(x)<14)&(z>=0)&(z<14)
        if i==3:
            # Each reloaded node contributes a contiguous face run.
            keep = np.zeros(len(x),bool)
            for role,m in hub():
                runs = np.flatnonzero(roles==role).reshape(-1,len(m.faces))
                centers = tri[runs].mean(axis=(1,2))
                chosen = runs[(abs(centers[:,0])<.01)&(centers[:,2]>0)]
                assert len(chosen)==1
                keep[chosen] = True
            tri[keep&(roles=='draw'),:,1] += 1.6
            tri[keep&(roles=='spoke'),:,2] += 2.04
            rgb[keep] *= 1.36
            return keep
        return np.ones(len(x),bool)
    compare('sibiu_roata',tri,rgb,views,filters)


if __name__=='__main__':
    main()
