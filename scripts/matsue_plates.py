"""python -m scripts.matsue_plates [--reload]"""
import sys
import numpy as np
from core.architecture import matsue
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lacquer='292631',left='b35627',right='efaa5a',strap='46728a',
                  **{'return':'395b71'},spline='ffd449',crib='e69845',water='24859c',
                  plinth='89857d',bridge='c88343',renji='b58659',sill='a76231')
    path = OUT/'matsue.glb'
    if '--reload' not in sys.argv:
        export(path,matsue.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.66,.39,-1],[0,13,-4],54,None),
             ('interior',[.56,.68,-1],[-5,4,0],11,(2,-3.5)),
             ('section',[-1,0,0],[0,14,-6],48,(0,0)),
             ('joinery',[.53,.34,-1],[-5,4.7,2.8],2.45,None)]

    def filters(i):
        if i==1:
            return tri[:,:,1].min(1)<6.18
        if i==3:
            keep = np.isin(roles,['left','right','strap','return','spline']) & (abs(tri[:,:,2].mean(1)-2.8)<.4)
            for role,axis,delta in [('left',0,-.34),('right',0,.34),('spline',2,-.36)]:
                tri[roles==role,:,axis] += delta
            for role,axis in [('strap',2),('return',0)]:
                mask = keep & (roles==role)
                tri[mask,:,axis] += .68*np.sign(tri[mask,:,axis].mean(1,keepdims=True)-views[3][2][axis])
            return keep
        return np.ones(len(tri),bool)
    compare('matsue',tri,rgb,views,filters)


if __name__=='__main__':
    main()
