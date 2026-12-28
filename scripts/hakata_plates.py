"""python -m scripts.hakata_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakata import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lacquer='c03520',indigo='234686',jade='148177',paper='ffe7b0',gold='ffbb38',
                  drift='ffc13f',hanger='ba4123',pole='e6a063',shoe='236777',caprail='236777',
                  hijiki='dd5226',hashira='ac351d',taruki='c98047',masu='f4bb53')
    path = OUT/'hakata.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    assert (roles=='drift').sum()==28*12
    views = [('exterior',[.38,.56,-1],[0,10,17],107,None),
             ('interior',[.54,-.22,-1],[-14,4,22],12,(2,17)),
             ('section',[-1,0,0],[0,14,19],57,(0,0)),
             ('joinery',[.68,.54,-1],[2.55,1,0],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<34)&(y<14)&(x<0)
        if i==2:
            return (x<18)|(roles=='ishi')
        if i==3:
            keep = (abs(x-2)<.51)&np.isin(roles,['hanger','drift','shoe','caprail','pole'])
            tri[keep&(roles=='drift'),:,0] += 1.25
            tri[keep&(roles=='caprail'),:,1] += .27
            tri[keep&(roles=='hanger')&(x>2),:,0] += .18
            return keep
        return np.ones(len(tri),bool)
    compare('hakata',tri,rgb,views,filters)


if __name__=='__main__':
    main()
