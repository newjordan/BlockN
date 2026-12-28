"""python -m scripts.kenroku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kenroku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ice='779eac',snow='f4faff',pine='245945',island='c7dbe0',mast='874322',
                  cord='ffbe50',gold='ffbc34',pillar='ad3922',paper='ffde93',masu='e87133',
                  band='324757',jaw='be6028',lid='823924',ferrule='ffc039',tie='95321b')
    path = OUT/'kenroku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.54,-1],[0,13,0],107,None),
             ('interior',[.35,.22,-1],[0,4,-12],15,None),
             ('section',[0,0,-1],[0,18,0],49,None),
             ('joinery',[.42,.83,-1],[8.8,26.3,32.84],4,None)]
    stock = tri.copy()
    x,y,z = tri.mean(1).T
    def filters(i):
        tri[:] = stock
        if i==1:
            return (y<8)&(z>-17)&(z<-4)&~np.isin(roles,['paper','sill','renji','snow','rafter','kawara'])
        if i==2:
            tri[:,:,2] = np.maximum(tri[:,:,2],0)
            return (stock[:,:,2].max(1)>0)&(z<22)&(abs(x)<22)&~np.isin(roles,["cord","pine","bough"])&((roles!="snow")|(np.hypot(x,z)<21.1))
        if i==3:
            tri[(roles=="ferrule")&(z<32.84),:,1] += .35
            tri[roles=='lid',:,1] += .55
            tri[roles=='band',:,1] -= .43
            return (abs(x-8.8)<2)&(z>30)&(y>25)&np.isin(roles,['lid','jaw','ferrule','band'])
        return np.ones(len(tri),bool)
    compare('kenroku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
