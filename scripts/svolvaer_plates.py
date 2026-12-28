"""python -m scripts.svolvaer_plates [--reload]"""
import sys
import numpy as np
from core.architecture.svolvaer import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(prow='b23a21',stern='e49849',pin='ffce38',pitch='26313b',fir='58606a',
                  umber='473838',red='922f22',gable='ae4228',gilt='efb84a',copper='438881',
                  mast='a4552c',rib='da994f',king='b64221',deck='b07847',crest='b03722')
    path = OUT/'svolvaer.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.24,.73,-1],[0,17,0],143,None),
             ('interior',[.41,.27,-1],[0,13,-37],40,None),
             ('section',[0,0,-1],[0,15,-46],38,None),
             ('joinery',[1,.32,-.38],[0,29,-34],9,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        tri[:] = stock
        if i in (1,2):
            a,b = (-47,-24) if i==1 else (-46.55,-45.45)
            keep = (tri[:,:,2].max(1)>a)&(tri[:,:,2].min(1)<b)
            tri[:,:,2] = np.clip(tri[:,:,2],a,b)
            return keep & (abs(x)<16)
        if i==3:
            keep = (abs(x)<1)&(z<-13)&np.isin(roles,['prow','stern','pin'])
            tri[roles=='stern',:,1] += 1.35
            tri[roles=='pin',:,0] += 1.95
            return keep
        return np.ones(len(tri),bool)
    compare('svolvaer',tri,rgb,views,filters)


if __name__=='__main__':
    main()
