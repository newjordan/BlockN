"""python -m scripts.kinkaku_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kinkaku
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffd662',leaf='efa928',bird='ffbf29',lake='539699',paper='fff5cd',
                  shadow='392620',bark='443633',cypress='59453e',fascia='ddab57',
                  masu='ffd058',hijiki='cd7221',cantilever='db8642',bolster='923f24',pile='50332b')
    path = OUT/'kinkaku.glb'
    if '--reload' not in sys.argv:
        export(path,kinkaku.members)
    tri,rgb,roles = reload(path)
    # Pull one rib upward in the last view to expose its front seat.
    views = [('exterior',[.55,.32,-1],[0,11,-1],34,None),
             ('interior',[-.48,.55,-1],[0,10,-1],16,(2,-3)),
             ('section',[-1,0,0],[0,12,-2],30,(0,-.05)),
             ('joinery',[1,-.24,-.42],[0,1,-8],3.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            rib = (roles=="cantilever") & (abs(x)<.2)
            tri[rib,:,1] += .55
            return rib | ((z<-6)&((roles=="bolster") | ((abs(x)<1.5)&(roles=="pile"))))
        if i==1:
            return (y>=7.84)&(y<12.99)&~np.isin(roles,['bark','cypress','taruki','fascia'])
        return (roles!='lake') if i==2 else np.ones(len(tri),bool)
    compare('kinkaku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
