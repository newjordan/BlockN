"""python -m scripts.okayama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.okayama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='858254',river='327789',gold='ffcb51',post='b73620',rail='cf4621',
                  plaster='23202a',renji='bf8654',barge='efb845',left='c37537',right='e8a460',
                  butterfly='98230f',king='b55629',ridge='db992a',keta='b22f16',tie='bd622d')
    path = OUT/'okayama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.43,-1],[0,11,13],76,None),
             ('interior',[1,.22,-.48],[0,9,0],14,None),
             ('section',[1,0,0],[0,14,14],51,None),
             ('joinery',[.34,1,-.72],[0,4.7,-3.68],5.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].max(1)<4.3)&(z<3.6)&((z>-3)|(y<6.2)|(y>10.17))&(y>5)&(y<11.2)&(roles!='kawara')
        if i==2:
            return (x<.2)&(x>-3)&~np.isin(roles,['bank','river','fill'])
        if i==3:
            keep = (abs(tri[:,:,0]).max(1)<2.1)&(z<-3)&(tri[:,:,1].min(1)>4.59)&np.isin(roles,['left','right','butterfly'])
            tri[keep&(roles=='left')] -= [.38,0,0]
            tri[keep&(roles=='right')] += [.38,0,0]
            tri[keep&(roles=='butterfly')] += [0,.75,0]
            return keep
        return np.ones(len(tri),bool)
    compare('okayama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
