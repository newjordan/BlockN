"""python -m scripts.otori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otori import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    red = 'db391d'
    COLORS.update(stave=red,collar=red,head=red,tie=red,tip=red,jaw=red,lintel=red,
                  standard=red,outrigger=red,yoke=red,table=red,rail=red,rack=red,
                  deck='cd965b',gold='ffd349',key='ffb432',water='458693',light='ffea93',
                  ballast='b1afa5',hoop='303439',tablet='192738',bark='443633',pad='827974')
    path = OUT/'otori.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.38,-1],[0,6,0],62,None),
             ('interior',[-.56,.55,-1],[0,3,52],19,(2,48)),
             ('section',[0,0,-1],[0,9,0],39,(2,.01)),
             ('joinery',[.54,.68,-1],[11.7,16,0],6.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<7)&(z>44)
        if i==2:
            return (z<8)&(roles!='water')
        if i==3:
            tri[roles=='key',:,1] += 2.1
            tri[(roles=='head')&(z<0),:,2] -= 1.3
            return np.isin(roles,['tie','tip','jaw','head','key'])&(x>0)
        return np.ones(len(tri),bool)
    compare('otori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
