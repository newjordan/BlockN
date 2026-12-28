"""python -m scripts.hita_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hita import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='296579',pile='b53618',arm='ef9332',seat='d79750',spar='ffcd78',
                  mast='a23e1a',tie='ce7032',basket='473129',fork='168785',pin='ef9812',
                  flame='ffac13',coal='ff4921',lantern='ff6338',wale='efad53',strake='964727')
    path = OUT/'hita.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.38,.64,1],[0,7,-2],98,None),
             ('interior',[.55,.38,1],[0,9,-12],32,None),
             ('section',[1,0,0],[3,10,-5],45,None),
             ('joinery',[1,.34,.46],[3,2.1,6.7],6.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z<-4.1)&(abs(x)<11.5)&~np.isin(r,['river','kawara','rafter','ridge'])
        if i==2:
            return (x>0)&(x<6)&(r!='river')
        if i==3:
            keep = (abs(x-3)<1)&np.isin(r,['mast','spar','fork','pin','bail','hanger','basket','coal','flame'])
            mask = keep&np.isin(r,['fork','mast'])
            tri[mask,:,0] += .55*np.sign(x[mask,None]-3)
            tri[keep&(r=='pin'),:,0] += 1.28
            return keep
        return np.ones(len(r),bool)
    compare('hita',tri,rgb,views,filters)


if __name__=='__main__':
    main()
