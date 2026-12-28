"""python -m scripts.okamoto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.okamoto import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(paper='fff6cf',earth='908567',pulp='579991',bamboo='ebba65',
                  link='df5427',pin='ffca38',frame='318586',head='328788',tub='ad6231')
    path = OUT/'okamoto.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.55,1],[0,3,-5],101,None),
             ('interior',[.49,.65,1],[0,2,-17],13,None),
             ('section',[1,0,0],[0,6,-17],17,None),
             ('joinery',[.52,.38,1],[0,2.6,-15.5],5.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((abs(x)<4)&(z<-12)&(z>-21)&~np.isin(roles,["earth","board","tie","collar","rafter","kawara","ridge","queen","vent"])) | ((roles=="board")&(z<-11)&(z>-23))
        if i==2:
            return (z<-9)&(x>=-3.8)&(x<=.2) | ((z<-9)&np.isin(roles,["board","lintel","tie","collar"])&(tri[:,:,0].min(1)<0)&(tri[:,:,0].max(1)>0))
        if i==3:
            keep = (abs(x)<3)&(z>-17)&(z<-14)&np.isin(roles,['link','head','frame','pin'])
            tri[keep&(roles=='link')] -= [0,0,.65]
            tri[keep&(roles=='pin')] += [0,0,.85]
            return keep
        return np.ones(len(tri),bool)
    compare('okamoto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
