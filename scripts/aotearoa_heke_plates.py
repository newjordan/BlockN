"""python -m scripts.aotearoa_heke_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aotearoa_heke import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(saddle='9e3722',heke='dc8032',peg='ffca49',red='be3421',heart='992f17',
                  inlay='fff1be',reed='dfab64',dark='382122',water='317581',barge='aa281b',
                  hull='944c21',thatch='ad733e',post='9d3523',spine='b44024',paddle='e1994a')
    name = 'aotearoa_heke'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.51,.53,-1],[0,6,0],93,None),
             ('interior',[.27,.23,-1],[0,10,21],36,None),
             ('section',[0,0,-1],[0,10,18],38,(2,17.5)),
             ('joinery',[.47,.91,-1],[0,19.6,17.7],5.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='heke',:,1] += 1.35
            tri[r=='peg',:,2] -= 2
            return np.isin(r,['saddle','heke','peg'])&(abs(z-18)<1.1)
        if i==1:
            return (z>12.5)&(z<36)&~np.isin(r,['thatch','cap'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
