"""python -m scripts.okunoin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.okunoin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(water='428da5',gilt='ffbf36',deck='d58b50',moss='677246',pin='ef9e30',
                  wedge='bd411c',jaw='cc8649',light='ffd261',bronze='404844',patina='387068',
                  skirt='493330',gold='ffbc34',granite='a59988',rail='bd2612',arch='902916',
                  hashira='c03418',pine='285644',paper='fff2dc',baluster='cd3818')
    path = OUT/'okunoin.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.64,-1],[0,5,10],105,None),
             ('interior',[-.38,.24,-1],[5,7,37],15,(2,32)),
             ('section',[-1,0,0],[0,10,14],87,(0,-.1)),
             ('joinery',[1,.58,-.65],[.3,2.5,0],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<14.9)&(x>0)&(z>28)&~np.isin(roles,['taruki','kawara','fascia'])
        if i==2:
            return (abs(x)<12)&(roles!='moss')
        if i==3:
            keep = (abs(x)<.5)&np.isin(roles,['wedge','jaw','pin'])
            tri[roles=='pin',:,0] += 1.1
            tri[roles=='wedge',:,1] += .63
            return keep
        return np.ones(len(tri),bool)
    compare('okunoin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
