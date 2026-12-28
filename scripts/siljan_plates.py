"""python -m scripts.siljan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.siljan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shingle='354358',trim='ffe4b2',red='ad3527',gilt='ffbf26',hip='793b2c',
                  bronze='df9339',tongue='683624',yoke='aa5723',hanger='df9c56',cotter='e53219',pivot='573825')
    path = OUT/'siljan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.44,-1],[0,26,0],92,None),
             ('interior',[.42,.36,-1],[0,34,0],21,None),
             ('section',[0,0,-1],[0,31,0],78,None),
             ('joinery',[.48,.95,-1],[0,37,0],6.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x*x+z*z<115)&(y<39)&(y>22)&((z>-1)|((y>29.5)&(y<38)))&~np.isin(roles,['shingle','trim','hip'])
        if i==2:
            return ((abs(z)<2.9)|((roles=="ishi")&(abs(z)<9)))&~np.isin(roles,['red'])
        if i==3:
            keep = (abs(x)<6)&(abs(z)<3)&np.isin(roles,['hanger','cotter','yoke'])
            from trimesh.transformations import rotation_matrix
            origin = np.array([0,36,0])
            tri[keep] = (tri[keep]-origin) @ rotation_matrix(.32,[1,0,0])[:3,:3]+origin
            tri[keep&(roles=="hanger")] += [0,2.2,0]
            tri[keep&(roles=='cotter')] += [0,2.2,-1.25]
            return keep
        return np.ones(len(tri),bool)
    compare('siljan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
