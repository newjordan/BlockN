"""python -m scripts.onbashira_plates [--reload]"""
import sys
import numpy as np
from core.architecture.onbashira import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='93846c',post='ac341a',arm='ef9332',seat='d79750',fir='ffcd78',
                  leg='a23e1a',tie='ce7032',binding='fcf5d7',socket='137273',axle='ef9812',
                  head='ffcb42',shoe='c45022',cheek='85502e',fall='fff2ca',stay='e1bf78')
    path = OUT/'onbashira.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.58,1],[0,10,-4],102,None),
             ('interior',[.56,.4,1],[0,7,-22],31,None),
             ('section',[1,0,0],[8,13,-4],60,None),
             ('joinery',[.95,.69,1],[8,2.4,.4],8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z<-12)&(abs(x)<8.5)&(y<10.5)&(r!='court')&~np.isin(r,['kawara','rafter'])
        if i==2:
            return (((x<15)&(x>1))|np.isin(r,['plate','ridge']))&(r!='court')
        if i==3:
            keep = (abs(x-8)<3)&np.isin(r,['shoe','socket','axle','head','cheek'])
            mask = keep&(r=='cheek')
            tri[mask,:,0] += .9*np.sign(x[mask,None]-8)
            tri[keep&np.isin(r,['axle','head'])] += [1.25,2.15,-1.35]
            tri[keep&(r=='socket')] += [0,.86,.51]
            return keep
        return np.ones(len(r),bool)
    compare('onbashira',tri,rgb,views,filters)


if __name__=='__main__':
    main()
