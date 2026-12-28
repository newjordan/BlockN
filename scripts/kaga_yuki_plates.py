"""python -m scripts.kaga_yuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kaga_yuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='256077',snow='eff7ff',braid='ffcf70',gold='ffb939',bed='bd5527',
                  lid='268a89',peg='ffb327',hashira='ba4320',rail='ef4724',masu='efa544',
                  keta='a53316',taruki='dd8749',knot='ae3421',fascia='374361')
    path = OUT/'kaga_yuki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.64,1],[0,10,0],116,None),
             ('interior',[.6,.43,1],[2,6,5],26,None),
             ('section',[1,0,0],[0,23,0],56,None),
             ('joinery',[.68,.64,1],[0,42.55,2.25],1.93,None)]
    x,y,z = tri.mean(1).T
    central = (np.hypot(x,z)<14.3)&(roles!='pond')
    def filters(i):
        if i==1:
            return central&(z>0)&(x<9)&(y<13)&~np.isin(roles,['snow','kawara','taruki','braid','renji','knot','gold','fascia'])
        if i==2:
            return central&(x<.01)
        if i==3:
            keep = (abs(x)<.26)&(z>1.98)&(y>19)&np.isin(roles,['bed','lid','peg','braid'])
            # Return to the cutting grid and explode jaws and pegs.
            v = tri[keep]
            v[:,:,1] += (v[:,:,2]-2.25)*2.75
            v[:,:,2] = v[:,:,2].clip(2,2.72)
            tri[keep] = v
            for role,dy in [('bed',-.23),('lid',.23),('peg',.88)]:
                tri[keep&(roles==role),:,1] += dy
            return keep
        return np.ones(len(tri),bool)
    compare('kaga_yuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
