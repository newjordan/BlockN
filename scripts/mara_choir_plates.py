"""python -m scripts.mara_choir_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mara_choir import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(yoke='ba5022',hanger='169584',key='ffd73b',bronze='489785',lip='fcb832',
                  boss='df912d',pipe='eeaa4c',copper='af5427',mast='9a3922',spire='ffbe24')
    path = OUT/'mara_choir.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.32,1],[0,30,0],117,None),
             ('interior',[.46,.35,1],[0,6,0],24,None),
             ('section',[1,0,0],[0,33,0],74,None),
             ('joinery',[.45,.5,1],[0,27,0],9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<16)&(tri[:,:,1].max(1)<=9.61)&(z<5)
        if i==2:
            return (x>-8)&(x<.1)
        if i==3:
            keep = (abs(x)<5)&np.isin(roles,['yoke','hanger','key'])
            tri[keep&(roles=='hanger'),:,1] -= 1.7
            tri[keep&(roles=='key'),:,1] += 1.2
            tri[keep&(roles=='key'),:,2] += 1.5
            return keep
        return np.ones(len(tri),bool)
    compare("mara_choir",tri,rgb,views,filters)


if __name__=='__main__':
    main()
