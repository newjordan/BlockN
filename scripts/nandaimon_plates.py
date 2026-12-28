"""python -m scripts.nandaimon_plates [--reload]"""
import sys
import numpy as np
from core.architecture import nandaimon
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(soseki='aea28d',hashira='89442a',nuki='ce7340',sashihijiki='ad4421',
                  masu='ffc076',makito='cd783c',keta='e0a259',bar='56332b',nio='c04b2c',
                  gold='ffd54b',hair='29222a',skirt='476861',dais='b59672',fascia='e3b987')
    path = OUT/'nandaimon.glb'
    if '--reload' not in sys.argv:
        export(path,nandaimon.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.47,.29,-1],[0,13,0],43,None),
             ('interior',[-.34,.22,-1],[10,3.65,-2],8,(2,-4.3)),
             ('section',[-1,0,0],[0,13,0],31,(0,2.5)),
             ('joinery',[1,.48,-.64],[12.5,9.4,-6.8],8,None)]

    def filters(i):
        if i==3:
            return (tri[:,:,0].mean(1)>11)&np.isin(roles,['hashira','sashihijiki','masu','makito'])
        if i==1:
            return ~np.isin(roles,['bar','kawara','taruki','fascia'])
        return np.ones(len(tri),bool)
    compare('nandaimon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
