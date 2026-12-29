"""python -m scripts.chiloe_quilla_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_quilla import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(port='ce5b28',starboard='ffaf51',drift='17dbbc',lock='ffd13c',
                  lining='da9551',rib='973916',sea='167e90',patina='28616c',sun='ffce44',
                  wall='eeb758',tower='ed9044',trim='fff1cf',deck='b97245',column='79301c',
                  capital='de6837',rust='aa4531',umber='773228',cedar='95402c',tide='407d93')
    name = 'chiloe_quilla'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.42,-.8],[0,16,-7],94,None),
             ('interior',[.24,.19,-1],[0,10,17],40,None),
             ('section',[0,0,-1],[0,7,0],36,(2,-.05)),
             ('joinery',[.6,.65,-1],[0,18.7,0],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            tri[r=='deck',:,2] = np.maximum(6,tri[r=='deck',:,2])
            return ((z>6)|((r=='deck')&(z>-1)))&~np.isin(r,['rust','umber','cedar','tide','lining','flashing'])
        if i==2:
            return (((z>-2)&(z<4))|np.isin(r,['lining','deck']))&(r!='tide')
        if i==3:
            tri[r=='starboard'] += [.95,.95,-.6]
            tri[r=='drift'] += [-.5,-.6,-1.4]
            tri[r=='lock'] += [0,1,.6]
            return (abs(z)<1)&np.isin(r,['port','starboard','drift','lock'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
