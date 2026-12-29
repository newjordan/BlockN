"""python -m scripts.sarawak_ruai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sarawak_ruai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='536951',rust='cc3822',ivory='ffe5ae',honey='ec922d',black='23192a',
                  ash='997358',umber='63372c',iron='794737',tooth='ffd082',crest='341925',
                  tie='b65420',belian='603125',key='ffbd29',mat='e9bf7b',pillow='98192b',reed='cb8848')
    name = 'sarawak_ruai'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-1,.76,-.78],[30,15,0],135,None),
             ('interior',[-.65,.49,-1],[-3,10,3],21,(2,-5)),
             ('section',[0,0,-1],[0,13,0],32,(2,-.3)),
             ('joinery',[-.53,.95,-1],[-6,6.55,0],6.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='tie',:,1] += 1.25
            tri[r=='tie',:,0] -= .3875
            tri[r=='key',:,2] -= 1.75
            return (x<12)&(abs(z)<1)&np.isin(r,['tie','belian','key'])
        if i==1:
            return (tri[:,:,0].max(1)<12)&(y<12.4)&((z<14)|(r=='runner'))&(r!='rail')
        if i==2:
            return (tri[:,:,0].max(1)<12)&((z<4)|(r=='runner'))&((abs(x)<11)|(r!='honey'))&~np.isin(r,['stringer','tread','rail','earth'])
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
