"""python -m scripts.kochi_yosakoi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kochi_yosakoi import members, bend
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground='708a75',street='dfc29d',hashira='cb4025',web='f3d796',tie='a4321f',
                  mat='e6ba57',indigo='296178',tier='a45635',ridge='e9a334',fascia='be3923',
                  pin='644137',hub='efa130',tongue='de3219',hammer='ffb722',anvil='365665',
                  leftCap='adce62',rightCap='adce62',leftBed='47937c',rightBed='47937c')
    path = OUT/'kochi_yosakoi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.64,.88,1],[0,6,0],221,None),
             ('interior',[.52,.48,-1],[0,7,20],36,None),
             ('section',[1,0,0],[0,9,20],32,None),
             ('joinery',[.67,.45,-1],[0,10.85,11],7.2,None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i==1:
            floor = np.isin(roles,["board","tier","tread","mat","indigo","sill"])
            return np.where(floor,np.abs(tri[:,:,0]).max(1)<=12,abs(x)<10)&(z>0)&~np.isin(roles,['street','ground','kawara','web','ridge','fascia','taruki'])
        if i==2:
            # Develop one sheared bay onto its transverse frame.
            courses = np.isin(roles,['kawara','taruki','ridge','fascia','tier','tread','mat','indigo','board','sill'])
            bay = courses&(tri[:,:,0].min(1)>=0)&(tri[:,:,0].max(1)<=6)&(z>0)
            tri[bay,:,2] -= tri[bay,:,0]*bend(6)/6
            return bay|(~courses&(abs(x)<1.3)&(z>0)&~np.isin(roles,['ground','street']))
        if i==3:
            keep = (abs(x)<1.4)&(abs(z-11)<3)&(y>7)&(y<13.01)&~np.isin(roles,['tie','hashira','masu','hijiki'])
            for s,name in [(-1,'left'),(1,'right')]:
                for r,d in [('Cap',.55),('Bed',-.55),('Strap',.55)]:
                    tri[keep&(roles==name+r)] += [s*.55,d,0]
            tri[keep&(roles=='pin'),:,0] -= .92
            return keep
        return np.ones(len(tri),bool)
    compare('kochi_yosakoi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
