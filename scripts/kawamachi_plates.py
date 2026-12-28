"""python -m scripts.kawamachi_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kawamachi
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(quay='ccac83',water='378794',tile='3e4d63',boards='ce8952',leaf='c67937',
                  guide='a74622',drawkey='ffbf19',crosshead='e69243',barrel='894525',rope='ffdb82',
                  joint_bed='ede5d5',batten='6a3420',riverbed='44717a',pier='553528')
    path = OUT/'kawamachi.glb'
    if '--reload' not in sys.argv:
        export(path,kawamachi.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.83,-1],[0,6,0],112,None),
             ('interior',[.21,.25,-1],[0,12,0],29,(2,-6.1)),
             ('section',[0,0,-1],[0,17,0],42,(2,-6)),
             ('joinery',[1,.62,-.75],[1.2,7.55,-6],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<17.7)&(abs(z)<10)&(abs(x)<13)&~np.isin(roles,['kawara','taruki','water','fascia'])
        if i==2:
            return z<10
        if i==3:
            keep = (abs(x-1.2)<.5)&np.isin(roles,['guide','crosshead','drawkey'])
            tri[roles=='guide',:,1] = np.maximum(tri[roles=='guide',:,1],6.5)
            tri[roles=='crosshead',:,0] += .85
            mask = roles=='drawkey'
            tri[mask,:,2] += np.sign(z[mask,None]+6)*.7
            tri[mask,:,1] += .6
            return keep
        return np.ones(len(tri),bool)
    compare('kawamachi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
