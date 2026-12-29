"""python -m scripts.bucovina_spic_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bucovina_spic import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hammer='94401e',spoke='e0974a',peg='ffbd28',gold='ffc23a',oak='874226',
                  amber='ffb639',wheat='efc05f',red='bd3521',wall='bd733a',mast='974f25',
                  star='edaf52',brace='af562e',bench='85351d',hip='b6743b',tie='b75723')
    name = 'bucovina_spic'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.88,.44,-1],[0,23,0],102,None),
             ('interior',[.42,.43,-1],[0,8,27],34,None),
             ('section',[1,0,0],[0,29,0],69,(0,0)),
             ('joinery',[.52,.56,-1],[13,14,0],6.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='spoke',:,1] += 1.05
            tri[r=='peg',:,2] -= 1.6
            return np.isin(r,['hammer','spoke','peg'])&(x>9)&(abs(z)<1)&(y<16)
        if i==1:
            return (z>18)&(z<45)&~np.isin(r,['ridge','kawara','wall','wheat','red','amber'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
