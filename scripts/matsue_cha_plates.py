"""python -m scripts.matsue_cha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsue_cha import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='dfaa51',kawara='354d62',post='9a321c',paper='fff5d8',rush='ded594',
                  heri='285443',tray='9d5429',lacquer='992315',bowl='79b89f',deck='c28c58',
                  pile='472926',bearer='b06332',joist='863423',counter='25abaa',bracket='de7834')
    file = OUT/'matsue_cha.glb'
    if '--reload' not in sys.argv:
        export(file,lambda: members(.85))
    tri,rgb,roles = reload(file)
    views = [('exterior',[.45,.65,1],[0,7,0],146,None),
             ('interior',[.44,.9,1],[0,2,0],22,None),
             ('section',[1,0,0],[0,14,0],40,None),
             ('joinery',[.42,1,.7],[0,.28,0],1.48,None)]
    x,y,z = tri.mean(1).T
    floor = (np.abs(tri[:,:,[0,2]]).max((1,2))<8.101)&(roles!="kawara")
    def filters(i):
        if i==1:
            return floor&(tri[:,:,1].max(1)<5.7)&((z<7)|(y<.45))
        if i==2:
            return (abs(z)<10)&(x>-10)&(x<.21)&((y>5.7)|floor)
        if i==3:
            keep = (abs(x)<9)&(abs(z)<9)&np.isin(roles,['bearer','joist','kusabi','counter'])
            tri[keep&(roles=='joist')] += [-.32,.42,0]
            tri[keep&(roles=='counter')] += [0,.17,0]
            tri[keep&(roles=='kusabi')] += [0,.17,.27]
            return keep
        return np.ones(len(tri),bool)
    compare('matsue_cha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
