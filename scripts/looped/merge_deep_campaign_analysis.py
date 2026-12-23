"""Merge per-host deep-campaign analysis outputs, preferring Spark figures."""
from __future__ import annotations
import argparse
import csv
import shutil
from pathlib import Path

APPEND = {'campaign_runs.csv', 'campaign_trigger_events.csv', 'campaign_trigger_hazard.csv',
          'campaign_layer_gain.csv', 'campaign_component_effects.csv'}


def read(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spark'); ap.add_argument('x11'); ap.add_argument('out')
    args = ap.parse_args()
    spark, x11, out = Path(args.spark), Path(args.x11), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in spark.glob('*.csv'):
        if p.name not in APPEND:
            shutil.copy2(p, out / p.name)
    for p in x11.glob('*.csv'):
        if p.name not in APPEND: continue
        a = read(spark / p.name) if (spark / p.name).exists() else []
        b = read(p)
        fields = list(dict.fromkeys(k for r in a + b for k in r))
        write(out / p.name, a + b, fields)
    for p in spark.glob('*.png'): shutil.copy2(p, out / p.name)
    for p in x11.glob('*.png'):
        if not (out / p.name).exists(): shutil.copy2(p, out / p.name)
    print('merged', spark, x11, '->', out)


if __name__ == '__main__':
    main()
