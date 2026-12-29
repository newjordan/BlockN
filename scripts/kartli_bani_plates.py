"""python -m scripts.kartli_bani_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kartli_bani import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cedar='a64a23',heart='f5ae52',drift='ffcd22',slate='314659',ash='526977',
                  copper='408989',screen='d49850',floor='b37344',rock='767274',tail='cf7131',
                  red='ce3923',blue='194377',gold='ffbf29',seat='eca458',post='ce8642',ember='ff5f15')
    name = 'kartli_bani'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'ember':[1,.14,.01]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.53,.56,-1],[0,8,0],91,None),
             ('interior',[.38,.24,-1],[0,13,5],39,None),
             ('section',[0,0,-1],[0,13,0],87,None),
             ('joinery',[.68,.87,1],[16,12.6,16],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['cedar','heart','drift'])&(tri[:,:,1].min(1)>=12)&(tri[:,:,1].max(1)<=13)&((y<13)|(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]>0))&(x> -1)&(z> -1)
            tri[r=='cedar',:,1] -= .85
            tri[r=='drift',:,1] += 1.65
            return keep
        if i==1:
            return (z>=0)&(abs(x)<20)&(z<20)&(r!="rock")
        if i==2:
            return (z>0)&(r!='rock')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
