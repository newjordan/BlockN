"""python -m scripts.sendai_sasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sendai_sasa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='aca292',fork='b44320',cap='168174',key='ffc336',axle='58332c',
                  yoke='cc6326',rim='aa3519',jade='149c89',gold='ffb53a',blue='3383cc',
                  sun='ff4932',rose='e92e63',ivory='fff1ce',hashira='b6361e',
                  hijiki='1b9981',mast='bd5426',kawara='304463')
    path = OUT/'sendai_sasa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.7,-1],[0,14,0],94,None),
             ('interior',[.55,.62,-1],[0,24,0],27,(2,-6)),
             ('section',[0,0,-1],[0,18,0],43,(2,0)),
             ('joinery',[.85,.62,-1],[6,32.45,0],3.35,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(abs(z)<10)&(y>10)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (abs(x)<11.1)&(abs(z)<11.1)&(roles!='court')
        if i==3:
            keep = (abs(x-6)<2)&(abs(z)<1)&np.isin(roles,['fork','axle','key','cap'])
            tri[keep&(roles=='cap')] += [0,.98,.35]
            tri[keep&(roles=='key')] += [0,.69,-.35]
            return keep
        return np.ones(len(tri),bool)
    compare('sendai_sasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
