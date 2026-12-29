"""python -m scripts.paro_mani_plates [--reload]"""
import sys
import numpy as np
from core.architecture.paro_mani import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(toe='df7928',heel='9c3820',shuttle='42d9c3',jade='178878',gold='ffc049',
                  bronze='ce7023',vermilion='ae2420',shake='623a37',joist='c58248')
    name = 'paro_mani'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-.47,.34,-1],[0,1,6],175,None),
             ('interior',[.52,.49,-1],[0,1.8,-4],11,(2,-7.6)),
             ('section',[1,0,0],[0,10,5],50,(0,0)),
             ('joinery',[1,.57,-.37],[1,-4,-4],5.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(tri[:,:,1].max(1)<5.01)&(y>-.2)&(z<6)
        if i==2:
            return (tri[:,:,0].min(1)<2)&(tri[:,:,0].max(1)>-2)
        if i==3:
            keep = (abs(x-1)<.26)&np.isin(r,['toe','heel','shuttle'])
            tri[r=='toe',:,1] -= .61
            tri[r=='heel',:,1] += .61
            tri[r=='shuttle',:,0] += 1.5
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
