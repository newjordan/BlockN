"""python -m scripts.shosoin_plates [--reload]"""
import sys
import numpy as np
from core.architecture import shosoin
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(aze='c68147', panel='af683a', door='582b1d', stilt='97532d',
                  capstone='cc9054', chest='ba4b24', strap='302b28', shelf='ddaa69',
                  purlin='974b29', tie='dba662', belt='6b3320', header='ffc266')
    COLORS['return']='eda965'
    path = OUT/'shosoin.glb'
    if '--reload' not in sys.argv:
        export(path,shosoin.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.32,-1],[0,10,0],49,None),
             ('interior',[.36,.78,-1],[9,7,0],23,(2,-4)),
             ('section',[0,0,-1],[0,10,0],46,(2,0)),
             ('joinery',[.84,.62,-1],[17.6,5.5,-5.6],2.7,None)]

    def filters(i):
        if i==1:
            return tri[:,:,1].max(1)<12.69
        if i==3:
            keep = np.isin(roles,['aze','return']) & (tri[:,:,1].max(1)<5.65)
            tri[roles=='return',:,1] += .52
            return keep
        return np.ones(len(tri),bool)
    compare('shosoin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
