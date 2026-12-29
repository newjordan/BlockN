"""python -m scripts.toba_tortor_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toba_tortor import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='ae5424',comb='ea9641',rattan='ffe36c',trestle='da7930',post='aa4829',
                  red='cd301b',black='2e1e1d',ivory='fff2c6',gold='f8aa2b',cap='ac3922',
                  thatch='323033',reed='574a42',earth='be8c63',bench='9d4927',seat='ec9957')
    name = 'toba_tortor'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.32,.83,-1],[0,9,0],116,None),
             ('interior',[.25,.17,-1],[0,12,41],28,None),
             ('section',[1,0,0],[0,13,35],36,None),
             ('joinery',[.6,.54,-1],[0,17,36],5,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['head','comb','rattan'])&(abs(z-36)<1.1)&(abs(x)<3)
            tri[r=='comb',:,1] += 1.1
            tri[r=='head',:,1] -= .65
            return keep
        if i==1:
            return (z>=36)&(abs(x)<10)&(y>0)
        if i==2:
            return (x<=0)&(x>=-9)&(z>16)&(y>0)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
