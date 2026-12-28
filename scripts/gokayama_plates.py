"""python -m scripts.gokayama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gokayama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='738660',hemp='ffce68',blade='ab4e29',collar='b07a50',
                  bamboo='edd08a',reed='a98252',rush='ba925c',straw='c19c68',
                  panel='a25c35',cord='ffce68',siding='7b452b',crest='533826')
    path = OUT/'gokayama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.33,-1],[0,10,0],58,None),
             ('interior',[.48,.32,-1],[3,10.8,1],13,(2,-5)),
             ('section',[0,0,-1],[0,13,0],31,(2,-.23)),
             ('joinery',[.64,.37,1],[5.2,14.1,.08],1.95,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<14.2)&((roles!="board")|(y<10))&~np.isin(roles,['reed','rush','straw','batten','panel','siding','renji'])
        if i==2:
            return ~np.isin(roles,['panel','renji'])
        if i==3:
            return (abs(z)<1)&np.isin(roles,['hemp','blade','collar'])
        return np.ones(len(tri),bool)
    compare('gokayama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
