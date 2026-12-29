"""python -m scripts.essaouira_thuya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.essaouira_thuya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(blue='1265ae',gold='ffbe42',lime='fff1cf',sand='dbb487',cedar='933d21',
                  jade='087155',glaze='21a57b',water='46ccde',screen='034583',pillar='78381d',
                  honey='e49344',thuya='ee9137',comb='0caba7',lintel='973e20')
    name = 'essaouira_thuya'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.54,.96,-1],[0,13,0],110,None),
             ('interior',[.44,.24,-1],[0,11,24],21,None),
             ('section',[1,0,0],[0,14,28],33,None),
             ('joinery',[.55,.55,-1],[0,10.8,26],12,None)]

    def filters(i):
        if i==3:
            mask = (abs(x)<2.49)&(z>22)&(abs(y-10)<1)&np.isin(r,['thuya','comb'])
            mask |= (abs(abs(x)-2.5)<1e-5)&(z>22)&(abs(y-10)<1)&(r=='comb')
            tri[r=='comb',:,1] += 1.5
            return mask
        if i==2:
            return (abs(x)<2.501)&(z>21)&(r!='sand')&(r!='partition')
        if i==1:
            return (abs(x)<12.5)&(z>21)&(y<20)&(r!='sand')&(r!='partition')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
