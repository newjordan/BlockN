"""python -m scripts.akinada_plates [--reload]"""
import sys
import numpy as np
from core.architecture.akinada import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(foot='674635',neck='b54a28',cheek='377387',key='ffba39',
                  pillar='bb3520',hashira='be301e',bracket='dd5625',gold='ffc04d',
                  paper='fff1d4',chigi='ecad3e',dais='b22a14',rail='d83b19')
    path = OUT/'akinada.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.84,.65,-1],[0,6,24],94,None),
             ('interior',[.44,.45,-1],[0,5,24],30,(2,20)),
             ('section',[-1,0,0],[0,6,24],24,(0,-.1)),
             ('joinery',[1,1.2,-1],[-10,-1.3,18],4,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i in (1,2):
            local = abs(z-24)<8.01
            if i==1:
                return local&~np.isin(roles,["spar","kawara","gold","ridge","chigi"])
            return local
        if i==3:
            keep = (abs(x+10)<1.1)&(abs(z-18)<1)&np.isin(roles,['neck','cheek','foot','key'])
            cheeks = keep&(roles=='cheek')
            # Seam faces lie exactly on z=18; classify them by outward normal.
            faces = tri[cheeks]
            normal = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
            side = np.sign(z[cheeks]-18)
            side[side==0] = -np.sign(normal[side==0,2])
            tri[cheeks,:,2] += side[:,None]*.74
            keys = keep&(roles=='key')
            tri[keys,:,1] += .52
            tri[keys,:,2] += 1.2
            tri[keep&(roles=='foot'),:,1] -= .22
            return keep
        return np.ones(len(tri),bool)
    compare('akinada',tri,rgb,views,filters)


if __name__=='__main__':
    main()
