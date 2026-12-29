"""python -m scripts.dyfi_bardd_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dyfi_bardd import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(blade='248078',collar='cb5226',ash='ffe36a',elm='ff9638',
                  tier='a75a34',trim='fff1ca',blue='253044',slate='405265',
                  neck='c74c24',seat='e1ae59',back='a33425',ruby='cc2318',gold='ffba32')
    path = OUT/'dyfi_bardd.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.26,.59,-1],[0,15,5],99,None),
             ('interior',[.5,.44,-1],[0,13,6],45,(2,-8)),
             ('section',[0,0,-1],[0,16,0],96,(2,0)),
             ('joinery',[.46,.28,-1],[34.7,22,0],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ~np.isin(roles,['blue','kawara','slate','trim'])&~((roles=='gold')&(x*x+z*z>140))
        if i==3:
            keep = (x>28)&(abs(z)<2)&np.isin(roles,['blade','collar','ash','elm'])
            for role,d in [('ash',-1.35),('elm',1.35)]:
                tri[keep&(roles==role)] += [0,0,d]
            return keep
        return np.ones(len(tri),bool)
    compare('dyfi_bardd',tri,rgb,views,filters)


if __name__=='__main__':
    main()
