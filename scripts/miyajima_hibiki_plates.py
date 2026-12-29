"""python -m scripts.miyajima_hibiki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.miyajima_hibiki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea="377d89",strap="c15c28",draw="ffd138",bed="e79326",shoe="da995a",
                  clay="56b5ab",joist="904327",cedar="eec784",pine="226044",amber="ffd858",
                  rail="de331c",post="c82e15",hashira="bb2d16",walk="e28f55",paper="fffad9")
    path = OUT/'miyajima_hibiki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.56,-1],[0,7,14],125,None),
             ('interior',[.48,.35,-1],[0,2,2],18,(2,-3)),
             ('section',[0,0,-1],[0,4,0],20,(2,-.02)),
             ('joinery',[1,.56,-.55],[0,-1.28,0],4.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z<10)&(y<8)&~np.isin(roles,['fascia','taruki'])&(roles!='sea')
        if i==2:
            return (abs(x)<10)&(tri[:,:,2].min(1)<7)&(roles!='sea')
        if i==3:
            keep = (abs(z)<1.19)&(abs(x)<6.29)&((abs(x)<1.25)|(roles=='joist'))&np.isin(roles,['clay','strap','shoe','draw','bed','joist'])
            tri[roles=="joist",:,0] = np.clip(tri[roles=="joist",:,0],-1,1)
            tri[roles=='joist',:,1] -= .38
            tri[roles=='draw',:,0] += .47
            tri[roles=='bed',:,0] += .47
            tri[roles=='draw',:,1] += .16
            tri[roles=='shoe',:,1] -= .58
            return keep
        return np.ones(len(x),bool)
    compare('miyajima_hibiki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
