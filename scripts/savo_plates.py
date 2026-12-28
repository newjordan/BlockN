"""python -m scripts.savo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.savo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(wall='ad3526',mast='f6be76',shake='275459',kawara='2d515b',spire='e9ad42',
                  shaft='ab4022',stile='288580',pin='ffbe2f',journal='df9056',collar='363f49',
                  pine='eab879',slat='bf5225',strut='e6a653',king='eeb467',bank='994229',bed='537e87')
    path = OUT/'savo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.74,1],[0,13,0],126,None),
             ('interior',[.36,.38,1],[0,9,34],21,None),
             ('section',[1,0,0],[0,12,36],54,None),
             ('joinery',[.62,.5,1],[0,6.4,34],9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<7)&(z>21)&(z<41)&(y<13)&~np.isin(roles,['shake','rib','ridge','king','strut','plate','sill','pine'])
        if i==2:
            return (x<.001)&(x>-9)&(z>12)&~np.isin(roles,['mast','wall','kawara','floor','spire'])
        if i==3:
            keep = (z>30)&(abs(x)<4)&np.isin(roles,['shaft','stile','pin','journal','collar'])
            v = tri[keep]-[0,7,34]
            c,s = np.cos(.86),np.sin(.86)
            tri[keep] = v@np.array([[1,0,0],[0,c,s],[0,-s,c]])+[0,7,34]
            tri[keep&(roles=='shaft'),:,1] += 1.4
            tri[keep&(roles=='pin'),:,2] += 1.45
            return keep
        return np.ones(len(tri),bool)
    compare('savo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
