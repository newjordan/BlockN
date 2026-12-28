"""python -m scripts.bonsho_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bonsho import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rock='796a56', bronze='327063', neck='926838', boss='dfaa49', stud='eab949',
                  rib='c49045', log='e47c2e', sling='f1c381', band='343641', dog='ffac23',
                  fork='bc4921', carrier='d89756', pillar='b3311d', post='883615')
    path = OUT/'bonsho.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.32,-1],[0,14,3],93,None),
             ('interior',[.41,.29,-1],[0,6,0],23,None),
             ('section',[0,0,-1],[0,9,0],34,(2,0)),
             ('joinery',[.62,.58,-1],[10,10.8,-1.8],6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(y<12.5)&(z>-4)
        if i==2:
            return (abs(x)<16)&(z<10)&(roles!='rock')
        if i==3:
            tri[roles=='dog',:,2] -= 1.5
            tri[roles=='carrier',:,1] += 1.55
            return (z<0)&np.isin(roles,['dog','fork','carrier','post'])
        return np.ones(len(tri),bool)
    compare('bonsho',tri,rgb,views,filters)


if __name__=='__main__':
    main()
