#!/usr/bin/env python3
"""
Download the map data travelmap.py needs into ./data:

  - land outlines and country borders (Natural Earth 1:50m, via the world-atlas package, ISC licence)
  - NASA Blue Marble satellite image and a topography map (shipped with the three-globe examples, MIT licence)

Usage:  python setup_data.py
"""
import json, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
CDN = 'https://cdn.jsdelivr.net/npm/'
FILES = {
    'land-50m.json': CDN + 'world-atlas@2/land-50m.json',
    'countries-50m.json': CDN + 'world-atlas@2/countries-50m.json',
    'earth-blue-marble.jpg': CDN + 'three-globe@2/example/img/earth-blue-marble.jpg',
    'earth-topology.png': CDN + 'three-globe@2/example/img/earth-topology.png',
}


def decode_arcs(topo):
    """TopoJSON arcs -> lists of [lon, lat]."""
    tf = topo.get('transform')
    arcs = []
    for arc in topo['arcs']:
        if tf:
            (sx, sy), (tx, ty) = tf['scale'], tf['translate']
            x = y = 0
            pts = []
            for dx, dy in arc:
                x += dx; y += dy
                pts.append([x * sx + tx, y * sy + ty])
        else:
            pts = [list(p) for p in arc]
        arcs.append(pts)
    return arcs


def ring(arcs, idx):
    out = []
    for i in idx:
        a = arcs[i] if i >= 0 else arcs[~i][::-1]
        out.extend(a if not out else a[1:])
    return out


def polygons(geom):
    t = geom['type']
    if t == 'GeometryCollection':
        for g in geom['geometries']:
            yield from polygons(g)
    elif t == 'Polygon':
        yield geom['arcs']
    elif t == 'MultiPolygon':
        yield from geom['arcs']


def land_rings(topo):
    arcs = decode_arcs(topo)
    return [ring(arcs, r) for poly in polygons(topo['objects']['land']) for r in poly]


def border_lines(topo):
    """Arcs shared by two different countries (like topojson.mesh(..., (a, b) => a !== b))."""
    arcs = decode_arcs(topo)
    owners = {}
    for gi, g in enumerate(topo['objects']['countries']['geometries']):
        for poly in polygons(g):
            for r in poly:
                for i in r:
                    owners.setdefault(i if i >= 0 else ~i, set()).add(gi)
    return [arcs[i] for i, o in sorted(owners.items()) if len(o) > 1]


def main():
    os.makedirs(DATA, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(DATA, name)
        if os.path.exists(path):
            print('have', name)
            continue
        print('downloading', url)
        urllib.request.urlretrieve(url, path)
    land = json.load(open(os.path.join(DATA, 'land-50m.json')))
    json.dump(land_rings(land), open(os.path.join(DATA, 'land.json'), 'w'))
    countries = json.load(open(os.path.join(DATA, 'countries-50m.json')))
    json.dump(border_lines(countries), open(os.path.join(DATA, 'borders.json'), 'w'))
    print('map data ready in', DATA)


if __name__ == '__main__':
    main()
