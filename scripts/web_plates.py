"""python -m scripts.web_plates [--reload]"""
import sys
from .flyer_plates import BuildRequest, build, export_mesh_artifact, OUT, compare
from .cathedral_plates import sheet

if __name__ == '__main__':
    if '--reload' not in sys.argv:
        result = build(BuildRequest(product='gothic-cathedral', detail='concept', seed=41))
        print([c for c in result.quality.checks if c.status=='fail'])
        assert result.quality.status == 'pass'
        export_mesh_artifact(result.scene, OUT / 'web.glb')
    compare(('flyers','web'), 'web-comparison')
    sheet('web')
