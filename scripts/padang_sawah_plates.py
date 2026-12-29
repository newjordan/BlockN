"""python -m scripts.padang_sawah_plates [--reload]"""
import sys
import numpy as np
from core.architecture.padang_sawah import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun='158d88',rain='ce6328',drift='ffce54',tip='ffb22a',crest='ca4520',
                  ijuk='293442',fibre='364455',charcoal='242a33',gilt='ffbe41',leaf='18938a',
                  lacquer='a42c19',pillar='ac431f',mat='ffdc8a',binding='f3bb42',tie='bb5122')
    path = OUT/'padang_sawah.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.38,.68,-1],[0,12,-14],116,None),
             ('interior',[.62,.55,-1],[0,12,0],39,(2,-5)),
             ('section',[-1,0,0],[0,21,0],50,(0,-.4)),
             ('joinery',[1,.38,-.75],[.35,20,0],3.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        hall = (abs(x)<37)&(z>-12.5)
        if i==1:
            return hall&~np.isin(roles,['ijuk','fibre','charcoal','rib','fan','crest','spine','tip','king'])
        if i==2:
            return (hall|(roles=='tread'))&(x<3)
        if i==3:
            keep = (abs(x)<1)&np.isin(roles,['sun','rain','drift'])
            tri[keep&(roles=='sun')] -= [.55,0,0]
            tri[keep&(roles=='rain')] += [.55,0,0]
            tri[keep&(roles=='drift')] += [1.7,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('padang_sawah',tri,rgb,views,filters)


if __name__=='__main__':
    main()
