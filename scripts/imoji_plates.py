"""python -m scripts.imoji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.imoji import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bronze='57867a',boss='d9a752',target='bc9047',eye='468579',
                  spindle='ca7b37',felloe='9d4825',cotter='ffcb43',collar='397881',
                  tip='cb7733',prong='cb7733',web='dc853f',chord='993923',
                  strut='c15929',mould='a05336',pier='ab4827',deck='922d1c',
                  hashira='b63620',mast='984325',fall='d09955')
    path = OUT/'imoji.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.36,-1],[0,7,0],102,None),
             ('interior',[.21,.19,-1],[0,18,0],20,(2,-1)),
             ('section',[0,0,-1],[0,13,0],74,(2,0)),
             ('joinery',[.8,.6,1],[1.8,24.6,3],2.8,None)]

    def filters(i):
        if i==3:
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,'spindle felloe cotter collar prong tip'.split()) & (x>0) & (z>0)
            tri[roles=='cotter',:,1] += .83
            tri[roles=='collar',:,2] += .85
            return keep
        return np.ones(len(tri),bool)
    compare('imoji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
