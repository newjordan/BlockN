# From a seed to a construction study

![Nine of the twelve built studies](catalog-studies.jpg)

## One design

```sh
python -m blockn roll rainbell-aqueduct --seed 85 --detail concept
python -m blockn make rainbell-aqueduct --randomize --seed 85 --detail concept --bundle builds/suns
```

The first command prints a request. The second builds the same design. Use `--variant firelily` to keep the order or `--param grade=7` to hold the drop in millimetres per metre. `make --randomize` fills **unset** controls. Explicit dimensions, style, openings, detail, variant and individual parameters win. A contradictory set still fails validation. Save the full request to replay a design; save the architecture document to preserve the exact pieces across changes to the rules.

`roll_request(product, seed)` in Python, `roll`, `make --randomize`, `agent series` and the desktop **Randomize** button share the draw. On desktop, use **Keep variant on randomize** for a historic form or a primitive. Explicit roof plans, orders and finishes stay pinned. Fractional dimensions survive the trip through the panel. Change the product or seed to discard unexposed choices from an earlier roll.

Stair run and rise follow tread count. Structural grids vary frontage and depth independently in whole bays. A rotunda keeps a circular plan. A house chooses dimensions compatible with its roof and stair. A Rainwright tower’s ceramic folds follow its petal count and twist; the aqueduct’s grade is independent of its stonework. These are visual construction models, not certified structures or flow simulations.

## Compare designs before exporting

```sh
python -m blockn explore facade --seed 41 --variant gothic --param rhythm=central \
  --count 3 --candidates 7 --max-members 2000 --report builds/measurements.json > studies.json
python -m blockn agent build studies.json --output builds/gothic-studies
```

`explore` compiles consecutive seeds at concept detail by default. It rejects builds that do not pass the quality gate, exceed the member budget or repeat a previous arrangement of member vertices (quantised to 0.1 mm). Changing only a label or paint colour cannot fill another slot. It first favours measured bearing coverage, then different orders and contrasting proportions, member counts and trade mixes. It reserves budget for the remaining designs. It does not silently relax a pin or return a partial set.

The report records candidate requests, rejection reasons, selected seeds and measurements. Unresolved bearings are members without a bed the vertical-load diagnostic could resolve, **not** a count of structural failures. The result on stdout is an ordinary agent recipe. Up to 64 candidates can be screened for 1–24 designs totalling at most 30,000 members. For one larger design use `make` instead. Screening builds real geometry; use `roll` for instant sampling.

```python
from core.architecture import explore

study = explore('facade', count=3, seed=41, candidates=7, variant='gothic',
                parameters={'rhythm': 'central'}, max_members=2000)
print(study['selected'], study['members'])
```

## Render the twelve studies

The atlas accepts any product in `python -m blockn catalog`. From a checkout, choose an empty directory:

```sh
python scripts/fantasy_atlas.py builds/catalog-studies --seed 80 --count 12 --products \
  facade timber-house classical-rotunda victorian-terrace rainbell-temple rainbell-aqueduct \
  rainbell-village orrery-citadel rainbell-castle rainbell-cathedral classical-building norman-shell-keep
```

Open `builds/catalog-studies/index.html`. Each plate links its measured render and individual replay recipe. `--drawings` adds sections and, where applicable, ceramic cutting sheets. The [Rainwright construction notes](RAINWRIGHTS.md) follow the watercourse from the first collector to the receiving cups.
