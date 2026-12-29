"""python -m scripts.brasov_sfat_plates [--reload]"""
import sys
import numpy as np
from core.architecture.brasov_sfat import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drop='b64c21',shaft='e89746',hammer='913818',inner='ffd137',outer='ffad12',
                  red='a82818',gold='ffc049',seat='eeac65',arch='d36926',copper='45827f',tracer='d98745')
    name = 'brasov_sfat'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.93,.53,-1],[0,16,0],107,None),
             ('interior',[.27,.16,-1],[0,14,12],51,(2,-2)),
             ('section',[0,0,-1],[0,20,0],51,(2,-1)),
             ('joinery',[.74,.5,-1],[14,12,0],10,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['drop','shaft','hammer','inner','outer'])&(abs(z)<1)&(x>12)&((x<13.7)& (r!='hammer') | ((r=='hammer')&(y<12)))&(y<16)
            tri[r=='shaft',:,2] += 2
            tri[r=='drop',:,2] -= 2
            tri[np.isin(r,['inner','outer']),:,2] -= 3.8
            return keep
        if i==1:
            return (z<38)&(y<31)&(r!='kawara')&(r!='copper')
        if i==2:
            return ((z<4)|(r=='tread'))&((r!='ishi')|(y>0))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
