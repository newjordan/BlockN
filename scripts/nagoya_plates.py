"""python -m scripts.nagoya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc119',scale='ffde66',eye='111122',visor='344457',court='aa9b83',
                  spindle='a72b18',fan='e89c4a',shaft='b05826',blade='bac7cb',walk='d7984c',
                  kawara='387271',parapet='482e24',landing='c18a58',fillet='c18a58')
    path = OUT/'nagoya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.52,-1],[0,11,17],91,None),
             ('interior',[-.55,.47,-1],[0,9,0],10,(2,-2.48)),
             ('section',[0,0,-1],[0,16,0],39,(2,-.1)),
             ('joinery',[1,1,-.4],[.56,4.65,-.36],4.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<12)&(abs(x)<5)&(z<5)
        if i==2:
            return (z<14)&(roles!='court')
        if i==3:
            fan = roles=='fan'
            step = np.rint((tri[:,:,1].min(1)-3)/.2)
            tri[fan,:,1] += .32*step[fan,None]
            tri[roles=='spindle',:,1] = 3+(tri[roles=='spindle',:,1]-3)*.145
            return (fan&(step<6))|(roles=='spindle')
        return np.ones(len(tri),bool)
    compare('nagoya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
