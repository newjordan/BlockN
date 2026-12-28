"""python -m scripts.tomyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tomyo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(paper='fff2ad',amber='ffad42',gilt='ffc23b',tracery='b6331c',
                  pendant='ad381d',cheekbeam='dc9553',lock='ffcf3b',rail='dc3920',
                  hashira='b03d23',hijiki='bb4621',masu='fcb345',fanrib='a6552b')
    path = OUT/'tomyo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.27,-1],[0,14,0],61,None),
             ('interior',[.36,.32,-1],[0,10,0],26,(2,-7.8)),
             ('section',[0,0,-1],[0,15,0],58,(2,0)),
             ('joinery',[.63,.54,1],[2.12,20,-7.55],3.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<21)&~np.isin(roles,['kawara','fanrib','fascia'])
        if i==3:
            keep = (abs(tri[:,:,0]-2).max(1)<.55)&(y>17)&(z<-6)&np.isin(roles,['pendant','cheekbeam','lock'])
            for s in (-1,1):
                tri[(roles=='cheekbeam')&((x-2)*s>0),:,0] += s*.43
            tri[roles=='lock',:,0] += 1.08
            return keep
        return np.ones(len(tri),bool)
    compare('tomyo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
