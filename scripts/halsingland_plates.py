"""python -m scripts.halsingland_plates [--reload]"""
import sys
import numpy as np
from core.architecture.halsingland import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='edecef',frost='a4c4ca',shake='405465',slate='526173',falun='a32d21',cream='fff5cd',
                  gold='ffb931',glass='fdba6d',pine='e7ac63',spruce='ad5031',key='15847e',linen='fff8de',pad='885031')
    path = OUT/'halsingland.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.87,-1],[0,6,0],134,None),
             ('interior',[.31,.23,-1],[0,13,0],40,(2,-12)),
             ('section',[0,0,-1],[0,13,0],34,(2,-.5)),
             ('joinery',[.13,.69,-1],[0,25.25,0],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            keep = (abs(z)<24)&(abs(x)<16)&(roles!='base')
            return keep & (~np.isin(roles,['snow','frost','purlin','pad']) if i==1 else ((z<6)|np.isin(roles,["plate","purlin","board","base"])))
        if i==3:
            keep = ((roles=="spruce")&(abs(x-z)<.4)&(abs(x+z)<4.1)) | ((roles=="pine")&(abs(x+z)<.4)&(abs(x-z)<7.95)) | ((roles=="key")&(abs(x)<.3)&(abs(z)<.3))
            for s in (-1,1):
                tri[keep&(roles=='pine')&(s*x>0)] += [s*.48,0,-s*.48]
            tri[keep&(roles=='key'),:,1] += 1.18
            return keep
        return np.ones(len(tri),bool)
    compare('halsingland',tri,rgb,views,filters)


if __name__=='__main__':
    main()
