"""python -m scripts.bugis_sao_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bugis_sao import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pier='85341e',bearer='df842d',tusk='ffdb39',red='b41d10',ink='221b28',
                  clay='793725',umber='532425',russet='994629',gold='ffbc36',grass='647845',
                  mat='e4be73',seat='bf2518',wall='af5827',path='cfad80',deck='c17b44',step='df9952')
    name = 'bugis_sao'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.35,.46,-1],[0,12,-4],155,None),
             ('interior',[.28,.52,-1],[0,19,20],56,(2,1)),
             ('section',[0,0,-1],[0,19,16],47,(2,15)),
             ('joinery',[.3,.66,-1],[0,4,-24.425],22,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='tusk',:,1] += 4.2
            tri[r=="pier",:,2] += 3.4
            return (abs(z+24.425)<1)&(abs(x)<7)&np.isin(r,['pier','bearer','tusk'])
        if i==1:
            return (abs(x)<17)&(y<27)&~np.isin(r,['clay','umber','russet'])
        if i==2:
            return (abs(x)<16.6)&(z<22)&~np.isin(r,["grass","path"])
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
