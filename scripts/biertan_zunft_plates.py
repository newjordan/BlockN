"""python -m scripts.biertan_zunft_plates [--reload]"""
import sys
import numpy as np
from core.architecture.biertan_zunft import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lead='486379',slate='304455',teal='396771',lime='ffe8bc',
                  clay='c8552e',oxide='a33b24',rose='ed7644',glass='ffb95c',
                  gold='eda646',tie='bb653f',pendant='f19b42',key='27cabb',
                  green='627951',bronze='ac944b',knee='bc5725',floor='ae805a',
                  oak='854323',band='702e1e',rafter='db7943')
    name = 'biertan_zunft'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'glass':[1,.45,.08]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.46,.59,-1],[0,21,0],149,None),
             ('interior',[.73,.43,-1],[0,13,40],31,None),
             ('section',[1,0,0],[0,12,40],27,None),
             ('joinery',[.95,.61,-.67],[0,16.5,40],4.6,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['tie','pendant','key'])&(abs(x)<1)&(z>30)
            tri[r=='pendant',:,1] += .86
            tri[r=='key',:,0] += 1.33
            return mask
        if i==2:
            return ((abs(x-5)<2.5)|((r=='floor')&(y<9)))&(z>30)&(r!='green')
        if i==1:
            return (abs(x)<12)&(z>30)&~((r=='band')&(z<40))&~np.isin(r,['green','ridge','rose','oxide','clay'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
