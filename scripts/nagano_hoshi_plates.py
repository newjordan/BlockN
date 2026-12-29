"""python -m scripts.nagano_hoshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagano_hoshi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='779489',gold='ffd159',copper='28a999',mat='e8cd88',paper='ffdf74',
                  lacquer='ae3925',wheel='c47937',liner='ffd057',box='df9e56',key='18aca9',
                  track='e9c289',axle='962f1c',saddle='a54322',king='d38343',taruki='be612e')
    path = OUT/'nagano_hoshi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.77,-1],[0,8,0],144,None),
             ('interior',[.43,.38,-1],[0,7,1],29,(2,-3)),
             ('section',[0,0,-1],[0,12,0],43,(2,7.6)),
             ('joinery',[.92,.48,-.8],[10,17.2,8],4.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11.2)&(abs(z)<10)&(tri[:,:,1].max(1)<15.41)&(~np.isin(roles,['court','web']))
        if i==2:
            return (abs(x)<21)&(z<11)&(roles!='court')
        if i==3:
            keep = (abs(x-10)<1)&(abs(z-8)<1)&np.isin(roles,['box','wheel','key','liner','axle','saddle'])
            for s in (-1,1):
                for r,d in [('box',.67),('key',1.02)]:
                    tri[keep&(roles==r)&(s*(z-8)>0)] += [0,0,s*d]
            tri[keep&(roles=='saddle')] += [0,.55,0]
            tri[keep&(roles=='wheel')] += [-1.23,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nagano_hoshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
