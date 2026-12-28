"""python -m scripts.iwakura_plates [--reload]"""
import sys
import numpy as np
from core.architecture.iwakura import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rock='796a56', bronze='327063', neck='926838', boss='dfaa49', stud='eab949',
                  rib='c49045', hammer="ed9138",tail="b33d19",drift="20bda5",gold="ffca45",rail="c53918", sling='f1c381', band='343641', dog='ffac23',
                  fork='bc4921', carrier='d89756', pillar='b3311d', post='883615')
    path = OUT/'iwakura.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.42,-1],[0,14,-5],115,None),
             ('interior',[.39,.24,-1],[2,30,0],16,(2,-3)),
             ('section',[0,0,-1],[0,22,0],49,(2,0)),
             ('joinery',[.53,.52,-1],[5.5,28,0],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<14)&(y<37)&(y>=24)
        if i==2:
            return (abs(x)<16)&(y>=0)&((y>=24)|(abs(x)<15.99)&(roles!="renji")&(roles!="pillar")&(roles!="rail")&(roles!="gold"))
        if i==3:
            keep = (abs(x)<11)&np.isin(roles,['hammer','tail','drift'])
            tri[keep&(roles=='hammer'),:,1] -= .38
            tri[keep&(roles=='tail'),:,1] += .38
            tri[keep&(roles=='drift'),:,2] -= .88
            return keep
        return np.ones(len(tri),bool)
    compare('iwakura',tri,rgb,views,filters)


if __name__=='__main__':
    main()
