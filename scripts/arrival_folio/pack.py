"""Make a local, replayable pair from the trial 21 inventory. Run from the lab.

    .venv/bin/python scripts/arrival_folio/pack.py short-A build/apprenticeship/first

The embedded engine is the frozen geometry revision, not a working-tree glob.
Only the two measured recipes are admitted. No network, installer or tests needed
at the destination. Build a *new* pair when the source geometry changes.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ENGINE = 'd60f912d146b5a820860b5365a191f6148260a30'
# The architecture registry imports the other architects eagerly. Include its
# Python sources, but not datasets, UI, build products or third-party packages.
CORE = ['core/architecture/*.py', 'core/generators/__init__.py', 'core/generators/classical.py',
        'core/architectural_geometry.py', 'core/generator.py', 'core/geometry.py',
        'core/materials.py', 'core/primitives.py', 'core/scene.py']


def plot(w, h, d, seed):
    return dict(product='kyoto-courtyard-machiya', width=w, height=h, depth=d, seed=seed,
                parameters=dict(street_gutter=True, deck_skirt=True))


def recipe(pair):
    trim = pair == 'trim-B'
    common = plot(4.8, 4.4, 12., 19)
    return dict(pair=pair, engine=ENGINE,
                bank=dict(name='Trim' if trim else 'Short', x=0.,
                          z=-7.035 if trim else -5.,
                          request=dict(product='mesopotamian-reed-mudhif', width=5., height=4.2,
                                       depth=16. if trim else 10., seed=73 if trim else 41,
                                       parameters={'arch-profile': 'peaked-arch'} if trim else {}),
                          fit=dict(bank_width=5., bank_length=17.46 if trim else 11.50, reach=1.50),
                          landing=dict(width=1.8 if trim else 1.6, lift=.02),
                          sha256=('2796e383144e23cd04b39be492e5a47cec72a4bf0358236f282f5c33e255bdcc' if trim else
                                  '73fe442b35710bd7bd2c5e504d96c048b96d311c1f28bbee114c6c6b87d19c0d')),
                street=dict(name='B' if trim else 'A', x=5.525 if trim else 8.825, z=0.,
                            plots=([plot(6.3, 5., 17., 107), common] if trim else
                                   [common, plot(4.8, 4.4, 23., 83)]),
                            entry=0 if trim else 1,
                            site=dict(apron_depth=.28, crossfall=.01, outfall_shoes=True,
                                      walk_depth=3.20, level=.075),
                            sha256=('3ef0f2c320cfeb93baa5535084d670a495eea738ea8fa56dd553a86f0b09c7c1' if trim else
                                    '5e17663b560d0fdcfd6f9032cb56e1be2e72cc523abd2359c4c8717e0273b7a4')))


def pack(pair, dest):
    if dest.exists():
        raise FileExistsError(dest)
    source = Path(__file__).parent
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        app = Path(tmp) / 'replay.pyz'
        subprocess.run(['git', 'archive', '--format=zip', '-o', app, ENGINE, '--', *CORE], check=True)
        with ZipFile(app, 'a') as bundle:
            bundle.writestr(ZipInfo('core/__init__.py'), b'')  # zipimport package root
            for name in ('__main__.py', 'plates.py', 'index.html'):
                bundle.writestr(ZipInfo(name), (source / name).read_bytes(), ZIP_DEFLATED)
            bundle.writestr(ZipInfo('recipe.json'), json.dumps(recipe(pair), indent=2) + '\n')
        subprocess.run([sys.executable, '-I', app, 'rebuild', dest], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair', choices=['short-A', 'trim-B'])
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    pack(args.pair, args.destination)
