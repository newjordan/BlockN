"""python -m scripts.chichibu_age_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chichibu_age import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(scissor='eea34e',key='ffbf22',shoe='af4522',journal='ffde82',pivot='ffe15c',
                  guide='663e31',red='c73820',gold='ffc02a',amber='ffcc67',flame='ff5524',
                  ink='302021',wheel='422623',street='978b80',jade='1d8774',blue='25428e',
                  plum='952257',masu='d26028',hijiki='b32521',makito='ecb768')
    path = OUT/'chichibu_age.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.73,.54,-1],[0,7,-16],154,None),
             ('interior',[.55,.44,-1],[0,17,0],23,(2,-5)),
             ('section',[0,0,-1],[0,15,0],33,(2,-5.75)),
             ('joinery',[.68,.48,-1],[3,2.8,-4.8],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==3:
            keep = (tri[:,:,1].min(1)<5)&(abs(z+4.8)<1.2)&np.isin(roles,['guide','key','journal','shoe','scissor'])
            tri[keep&(roles=='key')] += [0,0,-1.45]
            tri[keep&(roles=='journal')] += [0,.16,-.8]
            for sign in (-1,1):
                tri[keep&(roles=='guide')&(z*sign>-4.8*sign)] += [0,-.44,.62*sign]
            return keep
        if i in (1,2):
            return ((i==2)|(y<23))&(abs(x)<10)&(roles!='street')&((i==2)|~np.isin(roles,['kawara','taruki','fascia','saddle','spire']))
        return np.ones(len(tri),bool)
    compare('chichibu_age',tri,rgb,views,filters)


if __name__=='__main__':
    main()
