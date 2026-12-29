"""python -m scripts.rauma_koli_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rauma_koli import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(stern='a45728',stem='cf843f',lock='ffce36',sea='357488',rib='bc6734',
                  tar='782a21',red='ae3926',white='fff2cd',ochre='ecae3c',seat='eaab60',mast='923c21')
    name = "rauma_koli"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.52,.74],[0,11,0],136,None),
             ('interior',[1,.16,.43],[0,12,0],50,(0,-12)),
             ('section',[1,0,0],[0,12,0],87,(0,0)),
             ('joinery',[.48,.55,1],[0,25.6,0],9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.6)&(abs(x)<6.01)&np.isin(r,['stern','stem','lock'])
            for role,d in [('stern',-1),('stem',1)]:
                tri[keep&(r==role)] += [d*.62,d*.93,0]
            tri[keep&(r=='lock')] += [0,1,2.3]
            return keep
        if i==1:
            return (abs(z)<13)&(abs(x)<30)&(r!='sea')&~np.isin(r,['red','tar','white','ochre'])
        if i==2:
            return (abs(x)<3)&(r!='sea')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
