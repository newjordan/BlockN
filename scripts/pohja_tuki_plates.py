"""python -m scripts.pohja_tuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pohja_tuki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='aa3924',trim='fff2d5',glass='508fa2',crib='bd6136',cheek='d17035',
                  tie='f7b653',tusk='1ed8cd',tar='423839',slate='594543',gold='ffcc44',
                  copper='387d76',seam='6fb099',frame='dd9250',king='bf6030',bench='916035')
    COLORS['return']='a33d20'
    name = 'pohja_tuki'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.66,.44,-1],[0,25,0],82,None),
             ('interior',[.43,.44,-1],[0,7,20],24,None),
             ('section',[0,0,-1],[0,11,22],26,None),
             ('joinery',[1,.64,-.63],[9.4,10.4,22],4.5,None)]
    def filters(i):
        if i==3:
            mask = np.isin(r,['cheek','return','tie','tusk'])&(abs(z-22)<1.1)&((x>6)|(r=='tie'))
            tri[r=='tusk',:,1] += 1.1
            tri[r=='return',:,2] += np.sign(z[r=='return']-22)[:,None]*.5
            return mask
        if i==2:
            return (tri[:,:,2].min(1)<=23)&(tri[:,:,2].max(1)>=21)
        if i==1:
            return (z>16)&(tri[:,:,1].max(1)<14)&(x<10)&((x<8)|(z>22))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
