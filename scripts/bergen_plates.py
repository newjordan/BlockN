"""python -m scripts.bergen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bergen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(oxide='ae3020',ochre='efa932',cream='fff6db',rust='cb5626',trim='fff4cf',
                  pane='234253',fjord='46798b',quay='a87c54',jib='cd803b',hub='d38738',
                  spindle='f1c42a',rack='bf7834',tie='a5532c',brace='c48a4c',bundle='dbb585')
    for side in ('near','far'):
        COLORS.update({side+'foot':'884324',side+'shoe':'159686',side+'ring':'c14023'})
    path = OUT/'bergen.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.48,-.45],[6,13,0],166,None),
             ('interior',[-1,.54,-.53],[9,33,0],29,None),
             ('section',[-1,0,0],[0,21,0],47,None),
             ('joinery',[-.8,.58,-1],[-6,32,0],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(z)<7.3)&(x>0)&(x<22)&(y>25)&~np.isin(roles,['kawara','oxide','rafter'])
        if i==2:
            return (abs(z)<7.4)&(tri[:,:,0].max(1)>2)&(tri[:,:,0].min(1)<7)&(roles!='fjord')
        if i==3:
            offsets = dict(hub=(0,0,0),spindle=(0,0,-1.3))
            for side,d in [('near',-.57),('far',.57)]:
                offsets.update({side+'foot':(0,-.46,d),side+'shoe':(0,0,d),side+'ring':(0,.4,d)})
            keep = (abs(z)<2)&np.isin(roles,list(offsets))
            for role,offset in offsets.items():
                tri[keep&(roles==role)] += offset
            return keep
        return np.ones(len(tri),bool)
    compare('bergen',tri,rgb,views,filters)


if __name__=='__main__':
    main()
