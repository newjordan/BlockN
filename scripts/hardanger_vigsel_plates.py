"""python -m scripts.hardanger_vigsel_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger_vigsel import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(keel='ab4627',shoulder='db9048',dog='188a87',warp='ce6d2f',weft='ffba59',
                  copper='489182',gold='ffcc45',fjord='527988',shake='54657a',gable='a4432b',
                  stem='b94428',head='d07135',stave='b96334',pew='efab57',back='ad4928')
    name = 'hardanger_vigsel'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-.75,.44,-1],[0,19,0],102,None),
             ('interior',[-.85,.18,-1],[11,17,0],36,None),
             ('section',[-1,0,0],[0,16,0],48,None),
             ('joinery',[.62,.66,-1],[2,31.2,0],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['keel','shoulder','dog'])&(abs(x-2)<2.01)&(x>0)&(x<4)
            tri[r=='shoulder',:,2] += np.sign(z[r=='shoulder'])[:,None]*.95
            tri[r=='dog',:,1] += 1.45
            return keep
        if i==1:
            return (x>=0)&(z>-1)&~np.isin(r,['fjord','kawara','copper','shake','batten'])
        if i==2:
            return ((x>=0)&(x<6)|np.isin(r,["plate","rail","batten","ridge","sill"]))&~np.isin(r,['fjord','gable','stem','head'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
