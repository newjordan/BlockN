"""python -m scripts.gojunoto_plates [--reload]"""
import sys
import numpy as np
from core.architecture import gojunoto
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(masu='f7dfbc',makito='b62b16',hijiki='e05829',door='983320',
                  rail='e73515',railpost='c74019',strap='392e2e',keta='842d1f',
                  kurin='ecb44b',spoke='cd963c',lotus='ffc150',hoju='ffce56',
                  pin='ffe072',saddle='a83c1f',heartpost='71392a',spire='725139')
    path = OUT/'gojunoto.glb'
    if '--reload' not in sys.argv:
        export(path,gojunoto.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.18,-1],[0,27,0],60,None),
             ('interior',[-.58,.6,-1],[0,8,0],19,(2,-3)),
             ('section',[-1,0,0],[0,27,0],60,(0,-.65)),
             ('joinery',[1,.36,-.82],[-1.45,41,0],9.6,None)]

    def filters(i):
        if i==3:
            # Withdraw the pin toward the viewer's right to show the tunnel.
            tri[roles=='pin',:,0] -= 3.45
            return np.isin(roles,['pin','saddle','shinbashira','heartpost'])
        if i==1:
            return (tri[:,:,1].min(1)<14)&~np.isin(roles,['kawara','taruki','fascia','door','strap'])
        return np.ones(len(tri),bool)
    compare('gojunoto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
