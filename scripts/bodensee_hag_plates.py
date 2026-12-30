"""python -m scripts.bodensee_hag_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bodensee_hag import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='97542e',key='ffac23',bearer='d88b4e',lake='418787',walk='bf8548',
                  hazel='b27549',willow='ecbd71',reed='ca914e',rush='d4a45a',straw='e2b569',
                  bunk='dfa255',gable='b87035',strut='d4873e',palisade='874925')
    name = 'bodensee_hag'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.55,.85,-1],[0,4,0],81,None),
             ('interior',[-.65,.55,-1],[11,5,0],22,None),
             ('section',[-1,0,0],[11,5,0],14,None),
             ('joinery',[.8,.57,-1],[11.4,3.13,-3],2.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='key',:,0] += 1.05
            tri[r=='bearer',:,1] += .62
            return (abs(x-11)<.5)&(abs(z+3)<2)&np.isin(r,['fork','key','bearer'])
        if i==2:
            return ((abs(x-11)<.32)|((x>2)&np.isin(r,["joist","plate","lath","ridge"])))&(abs(z)<5)
        if i==1:
            return (x>2)&(abs(z)<5)&~np.isin(r,['reed','rush','straw','lath','lake'])&((z>0)|np.isin(r,["fork","joist","bearer","board","bunk","foot","key","collar","king","ridge"]))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
