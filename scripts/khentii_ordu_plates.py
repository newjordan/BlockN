"""python -m scripts.khentii_ordu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.khentii_ordu import members, roof, T
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(steppe='93854e',hide='4b2419',willow='e8a644',birch='ab4924',toono='d45420',
                  uni='eda03a',cream='fff4cc',felt='ebd7aa',indigo='184676',gold='ffcd43',lacquer='b02715')
    name = 'khentii_ordu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.18,.69,1],[0,2,-3],63,None),
             ('interior',[.21,.24,1],[0,3,0],23,None),
             ('section',[0,0,1],[0,3,0],23,None),
             ('joinery',[.55,.42,1],[0,roof(2.85),2.85],1.95,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = ((r=='toono')&(abs(x)<T*z+1e-6)&(z>2))|((r=='uni')&(abs(x)<.1)&(z>2))
            tri[r=='uni',:,2] += .79
            tri[r=='uni',:,1] -= .22
            return keep
        if i==2:
            return (abs(z)<2.23)&(abs(x)<11)&(r!='steppe')
        if i==1:
            return (z<0)&(x*x+z*z<115)&~np.isin(r,['steppe','cream','felt','indigo','gold'])
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
