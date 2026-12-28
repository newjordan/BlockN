"""python -m scripts.horyuji_plates [--reload]"""
import sys
import numpy as np
from core.architecture import horyuji
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cloud='e48838',daito='ba4325',ear='ffbd69',shoe='982e1b',lip='ffd180',
                  entasis='b04325',keta='a0331b',paper='ffeecb',gravel='c4bba9',paving='b7afa0',
                  pad='aaa799',plinth='aba599',column='aa3922',pale='cc572c',tie='cb6133')
    path = OUT/'horyuji.glb'
    if '--reload' not in sys.argv:
        export(path,horyuji.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.64,-1],[0,6,-4],119,None),
             ('interior',[.38,.47,-1],[0,7,-40],36,None),
             ('section',[0,0,-1],[0,21,1],89,(2,1)),
             ('joinery',[1,.34,-.54],[0,7,-43],6.3,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,2].max(1)<-31) & ~np.isin(roles,['kawara','fascia','taruki','paper','renji','gravel'])
        if i==3:
            tri[roles=='cloud',:,1] += .45
            tri[np.isin(roles,['shoe','lip']),:,1] += .9
            return np.isin(roles,['cloud','ear','daito','entasis','shoe','lip']) & (abs(tri[:,:,0].mean(1))<1) & (tri[:,:,2].mean(1)<-40) & ((tri[:,:,1].max(1)<8.5) | (roles=='lip') & (tri[:,:,1].max(1)<9))
        return np.ones(len(tri),bool)
    compare('horyuji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
