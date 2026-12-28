"""python -m scripts.ria_regata_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ria_regata import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(blue='2479a1',tile='e05a32',trim='ffbd35',lagoon='368b91',seat='fff1bc',
                  mast='963423',fork='bf6933',tongue='f3bb66',drawpin='119789',blade='cc3322')
    path = OUT/'ria_regata.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.86,.24],[0,6,0],175,None),
             ('interior',[.44,.52,-1],[0,6,44],29,None),
             ('section',[1,0,0],[0,13,47],35,None),
             ('joinery',[.71,.58,1],[0,3.7,38],2.65,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<20)&(z>29)&(y<12)&~np.isin(roles,["mast","brace","rail"])
        if i==2:
            return (x>-.4)&(x<2)&(z>29)
        if i==3:
            keep = (abs(x)<1)&(z>36)&np.isin(roles,['fork','tongue','drawpin'])
            tri[keep&(roles=='tongue'),:,1] += .38
            tri[keep&(roles=='fork')&(z>38),:,2] += .36
            tri[keep&(roles=='drawpin'),:,2] += .65
            return keep
        return np.ones(len(tri),bool)
    compare("ria_regata",tri,rgb,views,filters)


if __name__=='__main__':
    main()
