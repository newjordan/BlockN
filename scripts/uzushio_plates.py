"""python -m scripts.uzushio_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uzushio import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(pale='f3e9dc',coping='364354',sea='38788c',cliff='776859',court='bfa982',
                  plank='dbab70',chord='b63512',webbrace='d58e46',socket='884026',
                  bush='f4ae54',kingpin='b47a45',keeper='994119',upperkey='ffbf19',
                  lowerkey='e34214',thrust='e7ae33',lattice='bc7135',pier='837367')
    path = OUT/'uzushio.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.62,.63,-1],[0,4,6],222,None),
             ('interior',[.52,.34,-1],[77,17,21],45,(2,21)),
             ('section',[0,.08,-1],[0,-5,0],99,(2,0)),
             ('joinery',[.32,.42,-1],[0,-2.72,0],6.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>57)&(y>1)
        if i==2:
            return (abs(x)<48)&(roles!='sea')
        if i==3:
            offsets = dict(socket=(-1.85,0,0),bush=(0,.2,0),thrust=(0,.82,0),
                           keeper=(0,-.36,0),kingpin=(0,0,0),upperkey=(1.12,-.6,1.12),
                           lowerkey=(-.84,-.91,-.84))
            for role,d in offsets.items():
                tri[roles==role] += d
            return np.isin(roles,list(offsets))
        return np.ones(len(tri),bool)
    compare('uzushio',tri,rgb,views,filters)


if __name__=='__main__':
    main()
