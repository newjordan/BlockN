"""python -m scripts.voss_plates [--reload]"""
import sys
import numpy as np
from core.architecture.voss import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fir='bd4920',pine='dc9945',heel='ffcf24',toe='399f99',web='e1a45c',
                  chord='9f4121',red='922914',sun='ffbc42',gold='ffc648',deck='cd985d',
                  crown='244448',sand='ceb392',bench='a9623c',pale='902918')
    path = OUT/'voss.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.85,.51,-1],[0,12,0],108,None),
             ('interior',[.35,-.3,-1],[0,16,6],40,None),
             ('section',[0,0,-1],[0,15,0],40,None),
             ('joinery',[.49,.52,-1],[0,23,0],6,None)]

    long = np.isin(roles,['purlin','cap','sand'])
    original = tri[long].copy()
    def filters(i):
        if i in (1,2):
            tri[long,:,2] = original[:,:,2].clip(-.49,30 if i==1 else .49)
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>=-.49)&(z<30)&~np.isin(roles,['kawara','sand'])
        if i==2:
            return abs(z)<.85
        if i==3:
            keep = (abs(z)<1)&np.isin(roles,['fir','pine','heel','toe'])
            tri[roles=='fir'] -= [0,0,.55]
            tri[roles=='pine'] += [0,0,.55]
            tri[roles=='heel'] -= [0,1.05,1.4]
            tri[roles=='toe'] += [0,1.05,-1.4]
            return keep
        return np.ones(len(tri),bool)
    compare('voss',tri,rgb,views,filters)


if __name__=='__main__':
    main()
