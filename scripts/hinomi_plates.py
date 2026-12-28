"""python -m scripts.hinomi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hinomi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(spur="766a57",sun="bd271e",silk="fff6da",spar="bd3b19",yard="e59432",
                  lock="ffb526",horn="ad4423",bonnet="ed9954",pin="524636",collar="cd772e",ballast="55535a")
    path = OUT/'hinomi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.51,-1],[19,11,17],104,None),
             ('interior',[-.53,.8,-1],[41,21,0],21,None),
             ('section',[0,0,-1],[20,15,0],76,(2,0)),
             ('joinery',[.67,.5,-1],[42,32,-.4],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>32)&(y>18.75)&((y<22.35)|((y<23.01)&np.isin(roles,["tread","string"])))&~np.isin(roles,['plaster','renji'])
        if i==2:
            return (z<10)&(roles!='spur')
        if i==3:
            tri[roles=='lock',:,0] += np.sign(x[roles=='lock']-42)[:,None]*.52
            tri[roles=='bonnet',:,1] += .88
            tri[roles=="collar",:,1] += 1.75
            return (x>35)&np.isin(roles,['lock','horn','socket','heel','pin','bonnet','collar'])
        return np.ones(len(tri),bool)
    compare('hinomi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
