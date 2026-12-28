"""python -m scripts.yamato_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yamato import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sand='c49d73',stay='dd8123',peg='ffdc64',stile='b82e19',rail='ebad59',
                  axle='43251c',jamb='842912',eye='ec6021',journal='efb148',lath='ffe4a6',
                  hashira='c33519',beam='b82912',pale='f45123',sill='98281b',plate='fdf0c7')
    path = OUT/'yamato.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.82,.77,-1],[0,6,19],148,None),
             ('interior',[.78,.24,.55],[0,12,0],24,None),
             ('section',[1,0,0],[0,14,0],35,None),
             ('joinery',[1,.38,-.56],[-.5,12.65,-8.05],3.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<6)&(x>-21)&(z<5)&(y<14.85)&(y>8.65)&~np.isin(roles,['kawara','fascia','joist','taruki','shoe','plate'])
        if i==2:
            return ((abs(x)<2.12)|((abs(x)<21)&np.isin(roles,["ridge","board","beam","plate","sill"])))&(abs(z)<15)
        if i==3:
            keep = (x>-3.8)&(x<0)&(z<-7.19)&(y>9)&(y<14)&np.isin(roles,
                ['stay','peg','eye','journal','axle','jamb','stile','rail','lath'])
            for role,dx in [('stay',.34),('journal',.68),('jamb',.68),('peg',1.08)]:
                tri[(roles==role)&(x>-2),:,0] += dx
            return keep
        return np.ones(len(tri),bool)
    compare('yamato',tri,rgb,views,filters)


if __name__=='__main__':
    main()
