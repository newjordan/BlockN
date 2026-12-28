"""python -m scripts.dzong_plates [--reload]"""
import sys
import numpy as np
from core.architecture import dzong
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbd39',vermilion='a32918',jade='39a595',shake='465c68',
                  heel='944328',middle='cb7334',nose='a32a18',pin='ffd357')
    path = OUT/'dzong.glb'
    if '--reload' not in sys.argv:
        export(path,dzong.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.55,-1],[0,13,0],102,None),
             ('interior',[.55,.4,-1],[0,23,13],31,(2,5)),
             ('section',[0,0,-1],[0,18,10],79,(2,10)),
             ('joinery',[1,.76,-.6],[.65,27.8,-2.65],2.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<11)&(z>-4)&(y<26)&(y>20.8)&(roles!='plaster')
        if i==2:
            return z>0
        if i==3:
            keep = (x>0)&(x<1)&(z<0)&(y>26)&np.isin(roles,['heel','middle','nose','pin'])
            for role,d in [('middle',.16),('nose',.32),('pin',1.35)]:
                tri[keep&(roles==role),:,1] += d
            return keep
        return np.ones(len(tri),bool)
    compare('dzong',tri,rgb,views,filters)


if __name__=='__main__':
    main()
