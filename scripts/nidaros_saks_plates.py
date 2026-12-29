"""python -m scripts.nidaros_saks_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nidaros_saks import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun='ef9042',moon='b84223',drift='fff887',tar='29303a',umber='40383a',
                  ochre='de8736',gold='ffdb6a',amber='ffcf60',mast='cb783a',shoe='258b85',
                  birch='ffdf54',gable='863827',stave='873d25',bench='da9047',post='aa4c29')
    path = OUT/'nidaros_saks.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.94,.49,-1],[0,20,0],96,None),
             ('interior',[.32,.39,-1],[0,15,-9],39,(2,-16.6)),
             ('section',[0,0,-1],[0,16,0],46,(2,-.86)),
             ('joinery',[.58,.59,-1],[9,11.8,0.8],6.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ~np.isin(roles,['tar','kawara','umber','gable','stave','rib'])
        if i==2:
            return z<2
        if i==3:
            keep = (x>6)&(abs(z)<2)&np.isin(roles,['mast','shoe','birch'])
            tri[keep&(roles=='birch')] += [0,1.4,0]
            tri[keep&(roles=='shoe')] += [0,0,2.4]
            return keep
        return np.ones(len(tri),bool)
    compare('nidaros_saks',tri,rgb,views,filters)


if __name__=='__main__':
    main()
