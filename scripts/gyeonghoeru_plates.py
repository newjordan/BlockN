"""python -m scripts.gyeonghoeru_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gyeonghoeru import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='238d7b',cinnabar='c73927',pin='ffbf32',gold='ffcc51',lotus='ed663c',
                  pillar='b73226',pier='cbc6b3',pond='58949b',base='aba697',mat='e69332',
                  honey='e1a354',masu='289482',makito='cf4429',hijiki='419684',baluster='bd3520')
    path = OUT/'gyeonghoeru.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.52,.44,-1],[0,10,0],75,None),
             ('interior',[.25,-.56,-1],[6,12,1],15,None),
             ('section',[-1,0,0],[0,12,0],49,None),
             ('joinery',[.38,.98,-1],[0,13.95,0],8.6,None)]
    x,y,z = tri.mean(1).T.copy()
    original = tri.copy()
    def filters(i):
        if i==1:
            keep = (tri[:,:,2].max(1)>-2.5)&(tri[:,:,2].min(1)<8.0)&(y>6.5)&(y<14.7)&~((z<0)&np.isin(r,["masu","makito","hijiki"]))&(abs(x-6)<11)
            tri[:,:,2] = tri[:,:,2].clip(-2.5,8.0)
            return keep
        if i==2:
            tri[:] = original
            keep = (tri[:,:,0].max(1)>0)&(tri[:,:,0].min(1)<6)&(z>-20)&(y>=0)
            tri[:,:,0] = tri[:,:,0].clip(0,6)
            return keep
        if i==3:
            tri[:] = original
            keep = ((r!="pin")|(x*x+z*z>2.72**2))&(abs(z)<3)&(abs(x)<3)&(tri[:,:,1].max(1)<13.901)&(tri[:,:,1].min(1)>13.599)&np.isin(r,['jade','cinnabar','pin'])
            tri[r=='jade'] += [0,.55,0]
            tri[r=='pin'] += [0,1.14,0]
            return keep
        return np.ones(len(x),bool)
    compare('gyeonghoeru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
