"""python -m scripts.geunjeongjeon_plates [--reload]"""
import sys
import numpy as np
from core.architecture import geunjeongjeon
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(column='ae3824',paper='e7d9b3',lattice='286956',roll='293747',
                  salmi='14786e',arm='ce402c',shoe='305e71',ear='e9aa43',gold='ffc04a',
                  throne='d5261b',dais='b84825',beam='aa3526',purlin='248170',rafter='429273')
    path = OUT/'geunjeongjeon.glb'
    if '--reload' not in sys.argv:
        export(path,geunjeongjeon.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.45,-1],[0,10,0],83,None),
             ('interior',[.27,.34,-1],[0,7,1],19,(2,-3)),
             ('section',[0,0,-1],[0,12,0],66,(2,0)),
             ('joinery',[.84,.66,-1],[-4/3,11,-13],5.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return y<15
        if i==3:
            keep = (x>-8/3)&(x<0)&(z<-11)&np.isin(roles,['shoe','arm','salmi','ear'])
            tier = np.round((z+12)/(-.6))-1
            tier[roles=="shoe"] += 1
            # Longitudinal arms extend backwards past the tier centre.
            nose = roles=="salmi"
            tier[nose] = np.floor((tri[nose,:,1].min(1)-10-.15)/.6)
            tri[keep,:,1] += (tier[keep,None]-1)*.65
            tri[keep&(roles=='arm'),:,1] += .24
            tri[keep&(roles=='ear'),:,1] += .24
            return keep
        return np.ones(len(tri),bool)
    compare('geunjeongjeon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
