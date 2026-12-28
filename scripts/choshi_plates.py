"""python -m scripts.choshi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.choshi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cedar='c2763b',stave='dd9654',hoop='433637',moromi='592411',head='f4c766',
                  walk='ffce84',paper='fff1cd',hashira='a33418',pier='892811',keta='aa391b')
    path = OUT/'choshi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    assert (roles=='hoop').sum()==192*32*8
    views = [('exterior',[.38,.57,-1],[0,11,0],104,None),
             ('interior',[.44,.72,-1],[29,2,-12],21,(2,-19)),
             ('section',[0,0,-1],[0,21,22],42,(2,22)),
             ('joinery',[.45,.68,-1],[26,2.16,-15],6.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>4)&(y<5)&(z<-3)
        if i==2:
            return (z<30)&(z>5)
        if i==3:
            keep = (abs(x-26)<2.4)&(abs(z+15)<2.4)&np.isin(roles,['head','cedar','stave','hoop'])
            # Remove front staves and lift the top hoop clear of the rim.
            tri[keep&(roles=='hoop')&(y>3),:,1] += 1
            return keep&((z>-15)|(roles=='head')|(roles=='hoop'))
        return np.ones(len(tri),bool)
    compare('choshi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
