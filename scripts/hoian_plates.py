"""python -m scripts.hoian_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hoian import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post='982923',silk='fa3420',trim='ffb72f',jade='27aa90',arch='ac5027',
                  fork='9c3718',tongue='df8545',lip='c66e38',tine='ffcd40',bow='22a699',quay='887165')
    path = OUT/'hoian.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.33,.48,-1],[0,9,0],149,None),
             ('interior',[1,.25,-.58],[0,10,0],23,None),
             ('section',[0,0,-1],[0,6,0],29,None),
             ('joinery',[.58,.53,1],[0,5.5,4.8],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            centres = tri.reshape(-1,36,3).mean(1)
            tri[roles=="nuki",:,0] = np.clip(tri[roles=="nuki",:,0],-9,9)
            return np.repeat((abs(centres[:,0])<9)&(centres[:,1]>7.5)&(centres[:,1]<12.8),12)&~np.isin(roles,["kawara","rafter"])
        if i==2:
            return (z>0)&(abs(x)<16)
        if i==3:
            keep = (z>3)&(abs(x)<1.51)&np.isin(roles,['fork','tongue','lip','tine','bow'])
            tri[keep&np.isin(roles,['tine','bow']),:,2] += 1.65
            return keep
        return np.ones(len(tri),bool)
    compare('hoian',tri,rgb,views,filters)


if __name__=='__main__':
    main()
