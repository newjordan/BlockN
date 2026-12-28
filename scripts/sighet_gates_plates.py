"""python -m scripts.sighet_gates_plates"""
import sys
import numpy as np
from core.architecture.sighet_gates import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(green='869461',walk='cfb995',shake='3c4956',ash='566573',braid='eeae59',
                  log='a45d34',belt='613321',wind='da8940',pad='928273',stud='ffd264',
                  principal='bd6328',collar='e79340',yoke='c87b39',strap='78362b',draw='ffb521',bridge='8f4123',bronze='dd9c49',
                  finial='ffc346',knob='eca848',pale='d18e52',prop='ab542b')
    path = OUT/'sighet_gates.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.52,-1],[0,27,-7],145,None),
             ('interior',[.41,.21,-1],[0,28,49],15,None),
             ('section',[0,0,-1],[0,32,50],72,None),
             ('joinery',[.48,.43,-1],[0,31,47.4],4.8,None)]
    stock = tri.copy()
    x,y,z = tri.mean(1).T
    def filters(i):
        tri[:] = stock
        if i==1:
            tri[:,:,2] = np.maximum(tri[:,:,2],45.5)
            return (y>=24)&(y<32.4)&(stock[:,:,2].max(1)>45.5)
        if i==2:
            tri[:,:,2] = np.maximum(tri[:,:,2],46)
            return (stock[:,:,2].max(1)>46)&((z<50.4)|~np.isin(roles,["shake","ash"]))
        if i==3:
            mask = roles=='draw'
            tri[mask,:,2] += np.sign(x[mask,None])*1.08
            tri[mask,:,1] += .48
            return (z<50)&np.isin(roles,['strap','draw','bridge','yoke'])
        return np.ones(len(tri),bool)
    compare('sighet_gates',tri,rgb,views,filters)


if __name__=='__main__':
    main()
