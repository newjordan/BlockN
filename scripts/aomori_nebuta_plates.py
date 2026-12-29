"""python -m scripts.aomori_nebuta_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_nebuta import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(front='b54721',back='15817b',arm='db8733',tusk='ffdc36',azure='158bff',
                  red='ff3524',jade='139b81',amber='ffba24',cream='fff0b6',ink='191523',
                  gold='eea539',sword='e3eefb',post='b63515',wire='492220',seat='db9051')
    path = OUT/'aomori_nebuta.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={r:np.array(list(bytes.fromhex(COLORS[r])))/400
                                      for r in ('red','amber','cream','azure','jade')})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.29,-1],[0,14,22],151,None),
             ('interior',[.53,.36,-1],[0,12,16],49,None),
             ('section',[0,0,-1],[0,16,0],36,None),
             ('joinery',[.58,.39,-1],[0,7,0],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(y<23)&((x<9.5)|(z<4))
        if i==2:
            return (abs(x)<13.01)&(((z>-.3)&(z<4))|((y<2.01)&(abs(z)<5.01)))
        if i==3:
            keep = (abs(x)<4)&np.isin(roles,['front','back','arm','tusk'])
            tri[keep&(roles=='front')] += [1.7,0,-1.55]
            tri[keep&(roles=='back')] += [-1.6,0,.84]
            tri[keep&(roles=='tusk'),:,2] -= .96
            return keep
        return np.ones(len(x),bool)
    compare('aomori_nebuta',tri,rgb,views,filters)


if __name__=='__main__':
    main()
