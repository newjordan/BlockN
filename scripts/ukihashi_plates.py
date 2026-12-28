"""python -m scripts.ukihashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ukihashi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(axle='f2bb55',button='483633',tongue='b43e23',fork='d88c46',
                  rail='aa3221',walk='e6b477',wharf='c68852',pontoon='57352b',spine='87411b')
    path = OUT/'ukihashi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.59,1],[0,10,13],91,None),
             ('interior',[-.6,.78,1],[-22,9,0],30,None),
             ('section',[-1,0,0],[22,12,15],63,(0,22)),
             ('joinery',[.74,.8,.48],[23.55,6.6,14],4.3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x<-11)&(y>6.85)&(tri[:,:,1].max(1)<10.85)& (tri[:,:,1].min(1)>6.8)&~np.isin(roles,['plaster','renji','sill'])
        if i==2:
            return x>5
        if i==3:
            tri[roles=='axle',:,0] += .95
            mask = roles=='button'
            tri[mask,:,0] += np.where(x[mask,None]>23.55,1.15,-.4)
            tri[roles=='tongue',:,2] += .65
            return (x>22)&(z<18)&np.isin(roles,['axle','button','tongue','fork'])
        return np.ones(len(tri),bool)
    compare('ukihashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
