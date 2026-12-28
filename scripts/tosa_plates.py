"""python -m scripts.tosa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tosa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='267889',cedar='edab60',screen='fff2ca',gold='ffbe48',
                  pillar='b63422',eye='cc4927',journal='22b9ab',key='ffa825',
                  cap='854427',tenon='efae66',spar='ed4027',boom='e38839',bracket='c76438')
    path = OUT/'tosa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.15,1.25,-1],[0,4,47],161,None),
             ('interior',[.46,.21,-1],[0,9,62],31,(2,56)),
             ('section',[-1,0,0],[0,8,62],30,(0,0)),
             ('joinery',[.52,.55,-1],[0,.55,36],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i in (1,2):
            return (abs(x)<(17 if i==1 else 2))&(roles!='river')
        if i==3:
            keep = np.isin(roles,['journal','eye','key','cap','tenon'])&(abs(x)<1)&(abs(z-36)<1)
            tri[keep&(roles=='eye')]+=[1.35,0,0]
            tri[keep&(roles=='key')]-=[1.36,0,0]
            tri[keep&(roles=='cap'),:,1]+=.96
            return keep
        return np.ones(len(tri),bool)
    compare('tosa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
