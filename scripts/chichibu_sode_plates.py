"""python -m scripts.chichibu_sode_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_sode import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(street='313145',gold='ffbf45',red='be321d',paper='ffdc91',sun='ff5425',
                  indigo='164393',foam='fffad7',plum='893478',jade='15887d',wheel='482322',
                  bed='ae461f',lintel='d36e31',eye='198780',pin='f6c073',key='bb2321',arm='e79936')
    path = OUT/'chichibu_sode.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.45,-1],[0,19,0],198,None),
             ('interior',[.34,.5,-1],[18,7,-2],26,None),
             ('section',[1,0,0],[-18,24,0],52,None),
             ('joinery',[.48,.56,-1],[23.5,4.75,-7],4.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x-18)<16)&(tri[:,:,1].min(1)>3.19)&(tri[:,:,1].max(1)<11.21)&((roles!="board")|(y<4))&~np.isin(roles,["runner","kawara"])&((x>19)|(z>-4)|(roles=="board"))
        if i==2:
            return (x<=-17.9)&(x>-34)&(roles!='street')
        if i==3:
            keep = (abs(x-23.5)<1)&(abs(z+7)<2)&(y<6)&np.isin(roles,['bed','lintel','pin','key','eye'])
            for role,offset in [('bed',[0,-.35,0]),('lintel',[0,.75,0]),('pin',[-1.45,0,0]),('key',[.85,.25,-1])]:
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(x),bool)
    compare('chichibu_sode',tri,rgb,views,filters)


if __name__=='__main__':
    main()
