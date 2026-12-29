"""python -m scripts.reuss_binder_plates [--reload]"""
import sys
import numpy as np
from core.architecture.reuss_binder import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fir='e7a346',heart='be622f',fork='b94725',tusk='14cdb9',sill='e4af59',
                  mast='994525',pale='e5a860',brace='d89342',rail='b83e21',tie='b96528',
                  wind='efb651',cross='c77f38',strut='f3ba68',barge='dc994a')
    name = 'reuss_binder'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[1.46,.59,-1],[0,6,0],98,None),
             ('interior',[1,.45,-.68],[0,7,0],19,None),
             ('section',[1,0,0],[0,10,0],23,None),
             ('joinery',[.78,.56,-1],[0,.91,-6.22],3.9,None)]
    def filters(i):
        if i==3:
            mask = np.isin(r,['fork','sill','tusk'])&(abs(x)<1)&(z<1)
            tri[r=='tusk',:,1] += 1.48
            tri[r=='tusk',:,2] -= 1.6
            tri[r=='sill',:,2] -= 1.6
            return mask
        if i==2:
            return (tri[:,:,0].min(1)<=44.51)&(tri[:,:,0].max(1)>=43.49)
        if i==1:
            return (x<5)&(z>-3.05)&(y<14.6)&~np.isin(r,['kawara','purlin'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
