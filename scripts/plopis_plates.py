"""python -m scripts.plopis_plates [--reload]"""
import sys
import numpy as np
from core.architecture.plopis import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hill='677450',ash='66788a',bark='354453',slate='44596c',gold='ffcd54',
                  oak='9a572e',knee='db9450',stave='ae7145',bronze='efab42',clapper='482a23',
                  socket='9b4927',squinch='ffbc49',yoke='9a4121',lintel='603120')
    path = OUT/'plopis.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.46,.32,-1],[0,27,0],89,None),
             ('interior',[-.54,.52,-1],[0,24,0],19,None),
             ('section',[-1,0,0],[0,29,0],79,(0,-.01)),
             ('joinery',[.45,1,.72],[0,29,0],19,None)]

    saved = []
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            oak = (roles=="oak")&(tri[:,:,1].max(1)>21)&(x>-5.7)&(z>-5.7)
            # Clip on a temporary copy; section still needs the full shafts.
            saved.append((oak,tri[oak].copy()))
            tri[oak,:,1] = np.maximum(21,tri[oak,:,1])
            return ((y>=20.5)|((roles=='oak')&(tri[:,:,1].max(1)>21)))&(tri[:,:,1].max(1)<=28)&(z>-5.7)&(x>-5.7)&(abs(x)<7)&(z<7)&~np.isin(roles,['ash','slate','summer'])
        if i==2:
            mask,original = saved.pop()
            tri[mask] = original
            return (x<9)|(roles=='hill')
        if i==3:
            tri[roles=='squinch'] += [0,1.65,0]
            return np.isin(roles,['socket','squinch'])
        return np.ones(len(tri),bool)
    compare('plopis',tri,rgb,views,filters)


if __name__=='__main__':
    main()
