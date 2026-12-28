"""Entry point of replay.pyz. Check requires only the Python standard library."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from string import Template
import sys
import tempfile
from zipfile import ZipFile

APP = Path(sys.argv[0]).resolve()
FAMILIES = ('bank', 'street')
FILES = {'recipe.json', 'sections.json', 'index.html', 'replay.pyz'} | {
    k + ext for k in FAMILIES for ext in ('.glb', '-12.png', '-62.png', '.svg')}


def hashes(root):
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in sorted(FILES)}


def check(recipe):
    root = APP.parent
    actual = hashes(root)
    expected = json.loads((root / 'manifest.json').read_bytes())
    for key in FAMILIES:
        # A fresh checksum of a substituted model must not validate an old plate.
        if actual[key + '.glb'] != recipe[key]['sha256']:
            raise SystemExit(f'Stale evidence: {key}.glb differs from the frozen export')
    if actual != expected:
        bad = [name for name in actual.keys() | expected.keys() if actual.get(name) != expected.get(name)]
        raise SystemExit('Stale evidence: ' + ', '.join(sorted(bad)))
    print(f"{recipe['pair']}: {len(actual)} files match; both models match frozen exports")


def models(recipe, root):
    from core.architecture import BuildRequest, build, export_mesh_artifact
    from core.architecture.landing import bank_landing, fit_bank
    from core.architecture.street import level_street

    def native(request):
        result = build(request)
        if result.quality.status != 'pass':
            raise ValueError(f'Failed build: {request.product} seed {request.seed}')
        path = export_mesh_artifact(result.scene, root / 'native.glb')
        data = path.read_bytes()
        path.unlink()
        return data

    bank, street = recipe['bank'], recipe['street']
    fit = fit_bank(BuildRequest(**bank['request']), **bank['fit'])
    yield bank_landing(native(fit.request), reach=fit.reach, **bank['landing'])
    plots = [(p['width'], p['depth'], native(BuildRequest(**p))) for p in street['plots']]
    yield level_street(plots, **street['site'])


def rebuild(recipe, destination):
    from plates import plate

    if destination.exists():
        raise SystemExit(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / 'folio'
        root.mkdir()
        shutil.copyfile(APP, root / 'replay.pyz')
        with ZipFile(APP) as bundle:
            (root / 'recipe.json').write_bytes(bundle.read('recipe.json'))
            template = Template(bundle.read('index.html').decode())
        sections, columns = {}, {}
        for family, data in zip(FAMILIES, models(recipe, root), strict=True):
            case = recipe[family]
            if sha256(data).hexdigest() != case['sha256']:
                raise SystemExit(f"{case['name']}: geometry replay differs from frozen export")
            path = root / (family + '.glb')
            path.write_bytes(data)
            sections[family], columns[family] = plate(path, case)
        (root / 'sections.json').write_text(json.dumps(sections, indent=2, allow_nan=False) + '\n')
        (root / 'index.html').write_text(template.substitute(columns, engine=recipe['engine'][:7]),
                                         encoding='utf-8')
        (root / 'manifest.json').write_text(json.dumps(hashes(root), indent=2) + '\n')
        root.rename(destination)
    print(f"{recipe['pair']}: rebuilt {destination}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check')
    commands.add_parser('rebuild').add_argument('destination', type=Path)
    args = parser.parse_args()
    with ZipFile(APP) as bundle:
        brief = json.loads(bundle.read('recipe.json'))
    try:
        if args.command == 'check':
            check(brief)
        else:
            rebuild(brief, args.destination)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
