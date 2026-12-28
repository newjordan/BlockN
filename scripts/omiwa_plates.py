"""python -m scripts.omiwa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.omiwa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='c0ab89',bank='7c834c',fir='234837',pine='376247',pillar='cb361c',
                  sash='af2414',shimaki='e64018',kasagi='2c2020',copper='457973',tablet='f5ad35',
                  feather='f99c24',socket='ad4226',paper='ffebcc',post='b53816',panel='98351a')
    path = OUT/'omiwa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.51,-1],[0,10,14],129,None),
             ('interior',[.46,.29,-1],[0,10,0],19,(2,-2.8)),
             ('section',[-1,0,0],[0,12,0],33,(0,0)),
             ('joinery',[1,.58,-.75],[7,13.1,-34],3.65,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<12)&(y>3)&~np.isin(roles,["kawara","taruki","cap","fascia","ridge","king"])
        if i==2:
            return (abs(x)<6)&(abs(z)<12)
        if i==3:
            keep = (abs(x-7)<1)&(y>12)&np.isin(roles,['feather','socket'])
            tri[keep&(roles=='socket')] += [-.32,.5,0]
            tri[keep&(roles=='feather')] += [.32,-.5,0]
            return keep
        return np.ones(len(tri),bool)
    compare('omiwa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
