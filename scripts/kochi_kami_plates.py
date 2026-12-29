"""python -m scripts.kochi_kami_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kochi_kami import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(quadrant='eba039',journal='532819',bearing='b35826',dog='ef3117',stile='9e502d',
                  washi='ffefd4',indigo='216481',bamboo='c98646',clamp='b73b20',court='b7a088',
                  pulp='a4d9ce',rim='ce782e',king='be6734',tie='dc4924',board='cf996a')
    path = OUT/'kochi_kami.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.85,-.47],[0,7,0],146,None),
             ('interior',[-1,.68,-.7],[1,6,-30],41,None),
             ('section',[0,0,-1],[1,9,-30],31,None),
             ('joinery',[.52,.23,-1],[-5,6.5,-44],6.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>-13)&(x<15)&(z<-16)&(z>-44)&(y<14.7)&~np.isin(roles,['cap','kawara','ridge','king'])
        if i==2:
            return (x>-13)&(x<15)&(z>-45)&(z<-40.9)
        if i==3:
            keep = (abs(x+5)<4)&(z<-43)&np.isin(roles,['quadrant','journal','bearing','dog','stile'])
            tri[keep&(roles=='dog'),:,2] -= 1.85
            tri[keep&(roles=='quadrant'),:,2] -= .62
            return keep
        return np.ones(len(x),bool)
    compare('kochi_kami',tri,rgb,views,filters)


if __name__=='__main__':
    main()
