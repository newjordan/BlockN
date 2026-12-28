"""python -m scripts.tahoto_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_monuments import builder
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gilt='ffc454', jewel='efae38', lacquer='b63524', pillar='cd4326',
                  label='ffe7aa', drawer='914327', pull='f9bd36', rim='bb3022',
                  axle='e59751', socket='478278', thrust='544548', spoke='bf532a',
                  masu='e68f39', makito='fff1ce', hijiki='be3821', hashira='af3324')
    path = OUT/'tahoto.glb'
    if '--reload' not in sys.argv:
        export(path,builder('tahoto'))
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.42,-1],[16,16,2],69,None),
             ('interior',[.38,.42,-1],[33,4,5],14,None),
             ('section',[0,0,-1],[0,19,0],46,(2,0)),
             ('joinery',[.43,.69,-1],[33,1.47,5],4,(2,4.9))]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<7)&(abs(x-33)<8)&(abs(z-5)<8)
        if i==2:
            return x<16
        if i==3:
            return np.isin(roles,['spoke','axle','thrust','socket'])&(y<3)
        return np.ones(len(tri),bool)
    compare('tahoto',tri,rgb,views,filters)


if __name__=='__main__':
    main()
