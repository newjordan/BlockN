"""python -m scripts.pasaia_ontzi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pasaia_ontzi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tide="327780",heel="e19143",bill="ad4923",draw="20bca6",strop="ffb851",
                  keel="533438",rib="d28a46",strake="a04c29",wale="542e29",bearer="ae502d",
                  mast="713127",clay="bb4f31",oxide="d57342",screen="d29659",rake="d08037")
    name = "pasaia_ontzi"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[1,.67,-.49],[0,8,0],95,None),
             ('interior',[.62,.49,-1],[0,8,0],46,None),
             ('section',[1,0,0],[0,11,0],53,None),
             ('joinery',[.32,.64,-1],[6,17,-8],5,None)]

    def filters(i):
        if i==3:
            mask = (abs(x-6)<5)&(z<-6)&np.isin(r,['heel','bill','draw'])
            tri[r=='bill',:,1] += .9
            tri[r=='draw',:,2] -= 1.55
            return mask
        if i==2:
            return (tri[:,:,0].min(1)<-2.6)&(tri[:,:,0].max(1)>-4.5)
        if i==1:
            return (abs(z)<9)&(y<18.1)&(x<24)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
