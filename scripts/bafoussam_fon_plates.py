"""python -m scripts.bafoussam_fon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bafoussam_fon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ring='974728',iroko='c37740',pin='ffbd22',bone='fff0c9',coal='251821',
                  reed='df9948',amber='cd8038',wheat='edb866',rust='b33419',cane='d69750',
                  earth='a96944',court='d69465',clay='bb764c',mat='ffcf7a',crest='ffd333',seat='da9045')
    name = 'bafoussam_fon'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.27,.55,-1],[0,13,0],162,None),
             ('interior',[.26,.45,-1],[0,7,40],36,(2,33)),
             ('section',[0,0,-1],[0,24,36],56,(2,36)),
             ('joinery',[.52,.53,-1],[0,14,18],11,None)]
    x,y,z = tri.mean(1).T.copy()
    main_hall = (abs(x)<27)&(z>8)
    def filters(i):
        if i==3:
            tri[r=='ring',:,1] += 3
            tri[r=='pin',:,2] -= 3
            return np.isin(r,['iroko','ring','pin'])&(abs(x)<2.7)&(abs(z-19)<2)
        if i==2:
            return main_hall
        if i==1:
            return main_hall&(y<15)&~np.isin(r,['reed','wheat','amber','spar'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
