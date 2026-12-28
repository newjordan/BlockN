"""python -m scripts.senjokaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.senjokaku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(bench='857866',shoe='bfa889',mast='84422a',long='b46030',cross='b46030',
                  column='a03e21',tatami='d8c789',heri='304944',frame='502224',silk='ffeab4',
                  peak='427578',sun='cb321e',cord='be9229',spine='ac4324',crosscomb='ed9b48',
                  gilt='ffc854',boss='ffbe38',lacquer='276965',tie='833723',king='b87e49')
    path = OUT/'senjokaku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.69,.48,-1], [0,5,0], 86, None),
             ('interior', [.37,.11,-1], [0,5,4], 20, (2,-1)),
             ('section', [-1,0,0], [0,5,0], 66, (0,0)),
             ('joinery', [.68,.55,-1], [0,11,0], 4.5, None)]

    # Cull hidden backs of closed stock before rasterizing the close views.
    normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (normal @ views[i][1]>0)&(y>-.15)&(y<11.15)
        if i==2:
            return tri[:,:,0].min(1)<5.3
        if i==3:
            cross = (roles=='crosscomb')&(abs(z)<3)
            tri[cross,:,1] += .48
            keep = cross | ((roles=='spine')&(abs(x)<2.6))
            # Truncate remote teeth outside the detail window; otherwise long
            # cap triangles each generate full-screen candidate rectangles.
            for axis in (0,2):
                tri[keep,:,axis] = tri[keep,:,axis].clip(-5,5)
            return keep & (normal @ views[i][1]>0)
        return normal @ views[i][1]>0
    compare('senjokaku',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
