"""python -m scripts.yabusame_plates [--reload]"""
import sys
import numpy as np
from core.architecture import yabusame
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="b14025",raker="efae60",lock="4bbeb5",mat="dcc278",sand="bca781",pillar="c44220",bull="eb3516",shoe="9f5127")
    path = OUT/"yabusame.glb"
    if '--reload' not in sys.argv:
        export(path,yabusame.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.66,-.45],[0,6,5],153,None),
             ('interior',[.85,.48,-1],[0,6,15],32,None),
             ('section',[1,0,0],[0,9,15],25,(0,0)),
             ('joinery',[1,.55,-.55],[0,3.6,13],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(tri[:,:,0]).max(1)<=16.5)&(z>4.1)&(tri[:,:,1].max(1)<12.9)&~((z<8)&(y>3))
        if i==2:
            return (x>-2)&(z>4.1)
        if i==3:
            keep = (abs(x)<1)&np.isin(roles,['fork','lock','raker'])
            tri[keep&(roles=='raker'),:,1] += .85
            tri[keep&(roles=='lock'),:,0] += 1
            return keep
        return np.ones(len(tri),bool)
    compare('yabusame',tri,rgb,views,filters)


if __name__=='__main__':
    main()
