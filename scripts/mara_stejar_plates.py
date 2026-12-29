"""python -m scripts.mara_stejar_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mara_stejar import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(liprail="ab542c",tail="eead61",copper="d18b49",slate="526886",bronze="d99c45",lip="ffbd55",post="ba642f",bench="995333")
    COLORS.update(earth="99704d",clay="ae5232",gablewood="c05b32",fork='b74c25',blade='e59347',pin='22ac95',key='ffcc42',gold='ffce42',
                  red='ed421f',blue='25518a',hay='e2a456',reed='d49241',ochre='bb7233',deck='a65d30')
    name = "mara_stejar"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.65,.36,-1],[0,19,4],106,None),
             ('interior',[.12,.21,-1],[0,8,14],23,(2,6)),
             ('section',[-1,0,0],[0,26,4],91,(0,0)),
             ('joinery',[.6,.68,-1],[4.6,24,25.4],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='tail'] += [0,.82,0]
            return (y>23.4)&(y<24.05)&np.isin(r,['tail','liprail'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
