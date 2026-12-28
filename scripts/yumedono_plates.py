"""python -m scripts.yumedono_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yumedono import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='afa997', shoe='a3a299', hashira='c03721', ring='aa3222',
                  masu='efbb52', makito='448579', hijiki='cf4025', gilt='ffcc47',
                  paper='ffecca', jewel='ffb931', hip='243244', chord='ac5029',
                  strut='efae69', brace='c17843', purlin='993021', taruki='cd5237')
    path = OUT/'yumedono.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.35,.32,-1], [0,8,0], 34, None),
             ('interior', [.4,.6,-1], [0,6,1], 23, (2,-5)),
             ('section', [0,0,-1], [0,9,0], 33, (2,0)),
             ('joinery', [.65,.45,-1], [2.6,7,-10.8], 4.2, None)]

    def filters(i):
        if i==1:
            return ~np.isin(roles,['kawara','hip','taruki','fascia'])
        if i==3:
            return np.isin(roles,['hashira','nuki','kusabi','masu','makito','hijiki','ring','eaveplate']) & (tri[:,:,2].max(1)<-9)
        return np.ones(len(tri),bool)
    compare('yumedono',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
