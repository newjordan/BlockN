"""python -m scripts.oji_kitsune_plates [--reload]"""
import sys
import numpy as np
from core.architecture.oji_kitsune import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mat='bebb72',path='877970',paper='ffda75',lacquer='bb2414',ear='ef6937',link='d38949',
                  hinoki='f1bf76',shoe='3a9794',pivot='782720',axle='802428',hashira='a12812',bridge='daaa73')
    path = OUT/'oji_kitsune.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,1.12,-1],[0,8,0],147,None),
             ('interior',[.48,.46,-1],[9,10,0],21,(2,-4)),
             ('section',[0,0,-1],[0,10,0],43,(2,-.35)),
             ('joinery',[.48,.55,-1],[1.34,5.46,-.5],3.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z)<8)&(y<17)&(tri[:,:,0].min(1)>=0)&~np.isin(roles,['kawara','taruki','king','link','pivot','axle','shoe','hinoki'])
        if i==2:
            return abs(z)<7.95
        if i==3:
            keep = (abs(z)<1)&(y<9)&np.isin(roles,['link','axle','shoe','hinoki'])
            tri[keep&(roles=='shoe')&(z<0),:,2] -= .76
            tri[keep&(roles=='axle'),:,2] -= 1.12
            return keep
        return np.ones(len(tri),bool)
    compare('oji_kitsune',tri,rgb,views,filters)


if __name__=='__main__':
    main()
