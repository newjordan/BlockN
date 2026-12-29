"""python -m scripts.nara_sumi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nara_sumi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(north='e58c3b',south='ae4529',butterfly='ffc124',kingpost='593424',
                  drawer='9a3020',label='fff4bc',pull='eab331',gravel='b4ad99',race='456482',
                  shelf='e0994f',stile='e0994f',keeper='c57a32',spoke='e79842')
    path = OUT/'nara_sumi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.62,-1],[0,8,0],137,None),
             ('interior',[.44,.33,-1],[0,4,32],16,(2,25)),
             ('section',[0,0,-1],[0,9,32],27,(2,32)),
             ('joinery',[.35,.66,-1],[0,1.65,32],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i in (1,2):
            return (abs(x)<13)&(abs(z-32)<14)&(roles!='gravel')
        if i==3:
            keep = (abs(x)<2)&(abs(z-32)<2)&np.isin(roles,['north','south','butterfly','race'])
            tri[keep&(roles=='north')] += [0,.32,.46]
            tri[keep&(roles=='south')] += [0,.32,-.32]
            tri[keep&(roles=='butterfly')] += [0,1.62,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nara_sumi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
