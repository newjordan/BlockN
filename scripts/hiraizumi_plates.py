"""python -m scripts.hiraizumi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hiraizumi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbf45',ivory='ffedc5',copper='39877a',glass='324855',jade='206961',
                  velvet='aa2036',post='9a3924',pin='26cfbe',pole='df9936',line='ffdb77',bed='a74324')
    COLORS.update(fixed="b93b23",swing="faba38",strap="944022",ruby="c63329",stile="82351a",deck="bf9365",walk="b47339")
    file = OUT/'hiraizumi.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.35,.84,1],[0,10,0],154,None),
             ('interior',[.38,.28,1],[0,6,47],26,None),
             ('section',[1,0,0],[0,11,50],47,None),
             ('joinery',[.83,.32,-1],[8,4.7,36],6.8,None)]
    post_y = tri[roles=="post",:,1].copy()
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            tri[roles=="post",:,1] = np.minimum(tri[roles=="post",:,1],10)
            return ((y<10)|(roles=="post"))&(z<57)&(z>32)&(abs(x)<10)&(roles!="kawara")&(tri[:,:,1].max(1)<10.1)
        if i==2:
            tri[roles=="post",:,1] = post_y
            return (x<0)&(x>-11)&(z>29)&(z<71)
        if i==3:
            keep = (abs(x-8)<2)&(abs(z-36)<1.9)&np.isin(roles,['fixed','swing','pin','strap','stile','jade','ruby','gold'])&(y<8)
            tri[keep&(roles=='pin')] += [1.5,0,.25]
            return keep
        return np.ones(len(tri),bool)
    compare('hiraizumi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
