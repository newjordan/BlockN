"""python -m scripts.hue_plates [--reload]"""
import sys
import numpy as np
from core.architecture import hue
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(keo='e39d41',pillar='c43323',key='43d9bd',scroll='edbb62',
                  kawara='d79729',roll='ffcb4b',ridge='248e84',hip='248e84',
                  dragon='48af98',shell='52a598',gold='ffcb35',dais='b42720')
    path = OUT/'hue.glb'
    if '--reload' not in sys.argv:
        export(path,hue.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.66,.65,-1],[0,6,0],84,None),
             ('interior',[.42,.28,-1],[0,6,10],29,None),
             ('section',[1,0,0],[0,8,0],58,(0,0)),
             ('joinery',[1,.38,-.6],[0,11.6,-9],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((z>6)&(abs(x)<14)|(roles=="ishi")&(y<0))&~np.isin(roles,['kawara','roll','rafter','hip','dragon','ridge'])
        if i==2:
            return (abs(x)<1)|np.isin(roles,["spring","purlin","ridge","nuki","dais","ishi","gold"])
        if i==3:
            keep = (abs(x)<1)&(abs(z+9)<3)&np.isin(roles,['keo','key','pillar','scroll'])
            tri[keep&np.isin(roles,['keo','scroll']),:,1] += 1.1
            tri[keep&(roles=='key'),:,0] += 1.35
            return keep
        return np.ones(len(tri),bool)
    compare('hue',tri,rgb,views,filters)


if __name__=='__main__':
    main()
