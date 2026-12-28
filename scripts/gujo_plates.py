"""python -m scripts.gujo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gujo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='897763',water='289da7',red='ed3015',gold='ffbf45',beam='bb321b',
                  pin='eb8121',bed='ae4721',lid='eaa456',boss='f5ba38',hub='9b492a',
                  bamboo='a7bc45',ballast='454454',fork='894b25')
    path = OUT/'gujo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.76,-.69],[0,12,0],108,None),
             ('interior',[.75,.15,-1],[-36,22,15],29,None),
             ('section',[1,0,0],[-36,23,0],55,None),
             ('joinery',[.6,.55,-1],[-36,19.3,0],3.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<-24)&(z>0)&~np.isin(roles,['kawara','fascia'])&~((roles=='hashira')&(z<12))
        if i==2:
            return (abs(x+36)<1.3)|((x<-24)&np.isin(roles,['ridge','plate','beam','bank','water','ishi']))
        if i==3:
            keep = (abs(x+36)<2.5)&(abs(z)<1)&(y>17)
            # Exclude the upstream discharge rim just above the weighted heel.
            keep &= ~((roles=="bamboo")&(x<-37)&(y>20.18)&(np.ptp(tri[:,:,0],axis=1)<.1))
            tri[roles=='lid',:,1] += .51
            tri[roles=='boss',:,2] += .38*np.sign(z[roles=='boss',None])
            return keep
        return np.ones(len(tri),bool)
    compare('gujo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
