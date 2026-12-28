"""python -m scripts.castro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.castro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(port='b14a26',starboard='ed9638',drift='239b99',rib='9a421e',lining='ffdc98',
                  gold='f6aa31',mast='943825',slate='325674',blue='416789',cornice='fff3dc',
                  trim='fff3dc',glass='22708c',plate='964b25',pillar='bf6431',capital='efac48',
                  cross='ffd36e',back='964327',seat='df8637',louvre='ba5536')
    path = OUT/'castro.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.86,.40,-1],[0,15,-5],76,None),
             ('interior',[.32,.12,-1],[0,8,4],29,None),
             ('section',[0,0,-1],[0,9,0],30,(2,0)),
             ('joinery',[.56,.85,-1],[0,14.5,0],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].min(1)>-1)&(z<17)&(tri[:,:,0].max(1)<12.5)&(y<15)&~np.isin(roles,['principal','slate','blue','prop','purlin'])
        if i==2:
            return abs(z)<6
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['port','starboard','drift'])
            tri[keep&(roles=='port')] += [0,0,-.67]
            tri[keep&(roles=='drift')] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('castro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
