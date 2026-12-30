"""python -m scripts.sepik_tambaran_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sepik_tambaran import members, roof
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='858449',mast='a44927',yoke='eea247',rattan='ffdb56',bark='714022',
                  lime='fff3c0',coal='302124',rust='d3441d',ochre='e59224',reed='d2964f',
                  sago='bd803a',leaf='d59643',straw='ecaf5c',carving='edab67',post='cc7940',
                  ridge='77311e',knee='ab5429',rafter='c9783a',strut='e59352')
    name = 'sepik_tambaran'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.33,-1],[0,14,0],65,None),
             ('interior',[.56,.32,-1],[0,9,0],31,None),
             ('section',[0,0,-1],[0,10,-28],29,None),
             ('joinery',[.9,.42,-1],[2.1,roof(2,0)-1.5,0],4.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='yoke',:,0] += 2.48
            tri[r=="rattan",:,0] += .94
            return (abs(z)<.7)&((r=="yoke")|((x>0)&np.isin(r,["mast","rattan"])))
        if i==2:
            return (abs(z+28)<.6)&~np.isin(r,["sago","straw","leaf","lath"])
        if i==1:
            return (z>=-6)&(z<13)&~np.isin(r,['leaf','sago','straw','lath','reed','bank'])&((z>0)|(r!='rafter'))
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
