"""python -m scripts.nagasaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column='b32d1a',gold='ffbf37',scarlet='dd341d',jade='128c78',
                  paper='ffedc7',rail='c83724',fork='be4923',tongue='e09b50',peg='ffc445',
                  crest='ff9233',makito='13817b',masu='efaf40',hijiki='bc3321')
    path = OUT/'nagasaki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.74,.45,-1],[0,14,-7],101,None),
             ('interior',[.64,.68,-1],[0,18,17],40,(2,9)),
             ('section',[0,0,-1],[0,22,18],60,(2,18)),
             ('joinery',[-.8,.64,-1],[9,5.92,-49.5],2.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,['kawara','taruki','plaster','renji','fascia'])&(y<30)
        if i==3:
            keep = np.isin(roles,['fork','tongue','peg','gold'])&(abs(x-9)<1)&(abs(z+49.5)<1)
            keep &= (roles!='gold')|((abs(x-9)<.18)&(abs(z+49.5)<.29))
            tri[keep&np.isin(roles,['peg','gold']),:,:]+=[0,.94,-.94/6]
            tri[keep&(roles=='tongue'),:,2]+=.35
            return keep
        return np.ones(len(tri),bool)
    compare('nagasaki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
