#!/usr/bin/env python3
"""Generate the lunar site the demo drives on and renders, with TerrainGen.

The graded heightmap (tools/make_graded_pad.py) is 256 px over 1024 m, 4 m per pixel. That
is enough for the hillside but carries no craters, boulders or roughness. This script hands it
to TerrainGen as a raster source, upsamples it to --pixel-size, adds degraded craters, baked
boulders and fine roughness, and writes

  <out>.png         16-bit heightmap SCM reads (same mapping and height range as before)
  <out>_albedo.png  8-bit albedo the batch renderer drapes over the terrain tiles
  <out>.json        what was generated, read by main.cpp for the height range
  <out>_boulders.txt  boulders 0.5 m and up near the site, as rock meshes the demo places
                    as fixed rigid bodies (farther ones are baked into the heights)

so physics and rendering see the same ground. The work pad is kept: inside --pad-radius the
output is the graded surface, untouched; from there to --detail-radius TerrainGen's detail
fades in, so builders keep a level lane and rovers meet craters out in the field. The pad is
not left glassy, though. A second TerrainGen run over a flat source gives it small degraded
craters, roughness and pebbles only, added on top of the grade at --pad-detail strength, so it
reads as worked regolith while staying level at the scale of a machine.

Needs numpy, PIL, rasterio and trimesh, plus the `terraingen` CLI (TERRAINGEN or PATH).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import rasterio
import trimesh
from PIL import Image
from rasterio.transform import from_origin

WORLD = 1024.0
SRC_HMIN, SRC_HMAX = -25.0, 25.0

def write_geotiff(path, z, x0, y0, dx):
    """z[row][col] with row 0 at the top (north). (x0, y0) is the upper-left pixel's outer corner."""
    z = np.asarray(z, dtype=np.float32)
    with rasterio.open(path, 'w', driver='GTiff', height=z.shape[0], width=z.shape[1], count=1,
                       dtype='float32', transform=from_origin(x0, y0, dx, dx)) as dst:
        dst.write(z, 1)
        dst.update_tags(AREA_OR_POINT='Area')

def read_geotiff(path):
    """Returns (bands[b][row][col] float32, (x0, y0, dx, dy)), (x0, y0) the upper-left outer corner."""
    with rasterio.open(path) as src:
        t = src.transform
        return src.read().astype(np.float32), (t.c, t.f, t.a, -t.e)

def read_png16(path, hmin, hmax):
    img = np.array(Image.open(path)).astype(np.float64)
    if img.dtype != np.float64 or img.ndim != 2:
        raise ValueError('%s: expected one channel' % path)
    full = 65535.0 if img.max() > 255 else 255.0
    return hmin + img / full * (hmax - hmin)

def write_png16(path, z, hmin, hmax):
    q = np.clip(np.round((z - hmin) / (hmax - hmin) * 65535.0), 0, 65535).astype('>u2')
    Image.fromarray(q.astype(np.uint16)).save(path)

def pad_weight(n, center, pad_r, detail_r):
    """1 inside pad_r, 0 outside detail_r, smoothstep between; pixel (0,0) is the NW corner."""
    c = np.linspace(-WORLD / 2, WORLD / 2, n)
    x = c[None, :] - center[0]
    y = c[::-1][:, None] - center[1]
    r = np.hypot(x, y)
    t = np.clip((detail_r - r) / (detail_r - pad_r), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def boulder_styles():
    """TerrainGen's default boulder styles minus the rounded and spherical ones: up close those
    read as eggs, and the blocks around young craters are angular."""
    exe = os.environ.get('TERRAINGEN') or shutil.which('terraingen')
    schema = json.loads(subprocess.run([exe, 'schema'], capture_output=True, text=True, check=True).stdout)
    for d in schema['definitions'].values():
        for field in d.get('fields', []) if isinstance(d, dict) else []:
            if field.get('name') == 'styles' and isinstance(field.get('default'), list):
                return [st for st in field['default'] if st['name'] not in ('rounded', 'sphere')]
    sys.exit('terraingen schema has no boulder styles')

BOULDER_STYLES = None

def site_config(base_tif, args):
    n_out = int(round(WORLD / args.pixel_size)) + 1
    span = n_out * args.pixel_size
    area = {"pixel_size_m": args.pixel_size, "extent_m": {"center": [0.0, 0.0], "size": [span, span]}}
    n_alb = int(round(WORLD / args.albedo_pixel_size)) + 1
    alb_span = n_alb * args.albedo_pixel_size
    alb_area = {"pixel_size_m": args.albedo_pixel_size,
                "extent_m": {"center": [0.0, 0.0], "size": [alb_span, alb_span]}}
    tif = {"compression": "none"}
    crater_density = {"type": "power_law", "coefficient": args.crater_density * 10 ** -1.1, "exponent": 2.0}
    fresh_density = {"type": "power_law", "coefficient": args.fresh_density * 10 ** -1.1, "exponent": 2.0}
    return {
        "schema_version": 1,
        "source": {"type": "raster", "path": base_tif},
        "layers": [
            {"type": "craters", "seed": args.seed + 1, "min_diameter_m": 2.0, "max_diameter_m": args.max_crater,
             "degradation": {"type": "freshness"}, "ages": {"type": "uniform", "lifetime_gyr": 3.0},
             "density": crater_density},
            {"type": "craters", "seed": args.seed + 2, "min_diameter_m": 1.0, "max_diameter_m": 20.0,
             "degradation": {"type": "freshness"}, "ages": {"type": "uniform", "lifetime_gyr": 0.5},
             "density": fresh_density},
            {"type": "roughness", "seed": args.seed + 3, "rms_slope": args.rms_slope},
            {"type": "boulders", "seed": args.seed + 4, "sizes": {"type": "sp8023_intercrater"},
             "min_diameter_m": 0.1, "max_diameter_m": args.max_boulder,
             "model_threshold": {"min_diameter_m": args.model_boulder},
             "shapes": {"styles": BOULDER_STYLES, "weathering": 0.15}},
        ],
        "albedo": {
            "source": {"type": "synthetic", "value": 0.12,
                       "value_noise": [{"seed": args.seed + 5, "wavelength_m": 250, "amplitude": 0.3, "octaves": 5},
                                       {"seed": args.seed + 8, "wavelength_m": 40, "amplitude": 0.15, "octaves": 4}]},
            "layers": [{"type": "craters", "seed": args.seed + 6, "crater_layer": 1,
                        "max_maturity": 0.9, "interior_excess": 0.3, "ejecta_excess": 0.45,
                        "ejecta_exponent": 2.0,
                        "rays": {"count": {"kind": "uniform", "a": 12, "b": 24},
                                 "width_deg": {"kind": "uniform", "a": 3, "b": 9},
                                 "excess": 0.25}},
                       {"type": "craters", "seed": args.seed + 7, "crater_layer": 0,
                        "interior_excess": 0.08, "ejecta_excess": 0.1}],
        },
        "outputs": [
            dict({"type": "heightmap", "path": "heights.tif"}, **area, **tif),
            dict({"type": "albedo", "path": "albedo.tif"}, **alb_area, **tif),
            dict({"type": "crater_list", "path": "craters.csv"}, **area),
            dict({"type": "boulder_list", "path": "boulders.csv"}, **area),
            dict({"type": "boulder_models", "path": "boulders.gltf", "instanced": True}, **area),
        ],
    }, n_out

def pad_config(base_tif, args):
    """Small-scale relief only, over a flat source: what the work pad keeps of the field."""
    n_out = int(round(WORLD / args.pixel_size)) + 1
    span = n_out * args.pixel_size
    area = {"pixel_size_m": args.pixel_size, "extent_m": {"center": [0.0, 0.0], "size": [span, span]}}
    return {
        "schema_version": 1,
        "source": {"type": "raster", "path": base_tif},
        "layers": [
            {"type": "craters", "seed": args.seed + 11, "min_diameter_m": 0.5, "max_diameter_m": args.pad_max_crater,
             "degradation": {"type": "freshness"}, "ages": {"type": "uniform", "lifetime_gyr": 3.0},
             "density": {"type": "power_law", "coefficient": args.fresh_density * 10 ** -1.1, "exponent": 2.0}},
            {"type": "roughness", "seed": args.seed + 13, "rms_slope": args.rms_slope},
            {"type": "boulders", "seed": args.seed + 14, "sizes": {"type": "sp8023_intercrater"},
             "min_diameter_m": 0.05, "max_diameter_m": args.pad_max_boulder},
        ],
        "outputs": [dict({"type": "heightmap", "path": "pad_heights.tif", "compression": "none"}, **area)],
    }

def read_boulder_models(gltf_path):
    """Prototype meshes and placed instances from TerrainGen's instanced glTF (Y up).

    Returns (protos, nodes): protos[i] = (points Nx3, triangles Mx3) in the glTF's frame, and
    nodes = list of (proto, translation, rotation 3x3, scale 3) in the demo's Z-up world frame,
    placing a prototype point p at translation + rotation @ (scale * p)."""
    scene = trimesh.load(gltf_path, force='scene', process=False)
    names = list(scene.geometry)
    protos = [(np.asarray(scene.geometry[n].vertices, np.float64), np.asarray(scene.geometry[n].faces, np.int64))
              for n in names]
    index = {n: i for i, n in enumerate(names)}
    yup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    nodes = []
    for node in scene.graph.nodes_geometry:
        m, geometry = scene.graph[node]
        linear = m[:3, :3]
        scale = np.linalg.norm(linear, axis=0)
        nodes.append((index[geometry], yup @ m[:3, 3], yup @ (linear / scale), scale))
    return protos, nodes

def quat_wxyz(r):
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    t = np.trace(r)
    if t > 0:
        k = 0.5 / math.sqrt(t + 1.0)
        q = (0.25 / k, (r[2, 1] - r[1, 2]) * k, (r[0, 2] - r[2, 0]) * k, (r[1, 0] - r[0, 1]) * k)
    else:
        i = int(np.argmax(np.diag(r)))
        j, l = (i + 1) % 3, (i + 2) % 3
        k = 2.0 * math.sqrt(1.0 + r[i, i] - r[j, j] - r[l, l])
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * k
        v[j] = (r[j, i] + r[i, j]) / k
        v[l] = (r[l, i] + r[i, l]) / k
        q = ((r[l, j] - r[j, l]) / k, *v)
    q = np.array(q)
    return q / np.linalg.norm(q)

def write_boulders(path, protos, nodes):
    """Text file the demo reads: a header, then per prototype P <id> <nv> <nt> with v and t lines,
    then per boulder B <proto> tx ty tz qw qx qy qz sx sy sz (point = t + q * (s * p))."""
    used = sorted({n[0] for n in nodes})
    remap = {p: i for i, p in enumerate(used)}
    with open(path, 'w') as f:
        f.write('# TerrainGen boulder models for the lunar site: prototypes in their own frame, then\n')
        f.write('# one B line per placed boulder: prototype, position, rotation (w x y z), scale.\n')
        f.write('boulders %d %d\n' % (len(used), len(nodes)))
        for p in used:
            pts, tri = protos[p]
            f.write('P %d %d %d\n' % (remap[p], len(pts), len(tri)))
            f.writelines('v %.5f %.5f %.5f\n' % tuple(q) for q in pts)
            f.writelines('t %d %d %d\n' % tuple(t) for t in tri)
        for p, t, r, sc in nodes:
            vals = list(t) + list(quat_wxyz(r)) + list(sc)
            f.write('B %d ' % remap[p] + ' '.join('%.7g' % v for v in vals) + '\n')

def bake_domes(site, boulders, n, hmin_world=-WORLD / 2):
    """Draws boulders into the heights as domes of their exposed height, for the far field."""
    px = WORLD / (n - 1)
    for x, y, d, h, burial in boulders:
        a = 0.5 * d
        top = h * (1.0 - burial)
        i0, i1 = int(np.floor((x - a - hmin_world) / px)), int(np.ceil((x + a - hmin_world) / px))
        j0, j1 = int(np.floor((WORLD / 2 - y - a) / px)), int(np.ceil((WORLD / 2 - y + a) / px))
        i0, j0 = max(i0, 0), max(j0, 0)
        i1, j1 = min(i1, n - 1), min(j1, n - 1)
        if i1 < i0 or j1 < j0:
            continue
        xs = hmin_world + np.arange(i0, i1 + 1) * px
        ys = WORLD / 2 - np.arange(j0, j1 + 1) * px
        q = 1.0 - ((xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2) / (a * a)
        site[j0:j1 + 1, i0:i1 + 1] += top * np.sqrt(np.clip(q, 0.0, None))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', default='data/terrain/terrain2_graded.png')
    p.add_argument('--src-range', type=float, nargs=2, default=(SRC_HMIN, SRC_HMAX), metavar=('HMIN', 'HMAX'),
                   help='heights gray 0 and 65535 of --src stand for, m')
    p.add_argument('--out', default='data/terrain/lunar_site', help='output prefix')
    p.add_argument('--pixel-size', type=float, default=0.25, help='meters per heightmap pixel')
    p.add_argument('--albedo-pixel-size', type=float, default=0.5, help='meters per albedo pixel')
    p.add_argument('--pad-radius', type=float, default=62.0, help='graded surface kept untouched inside this')
    p.add_argument('--detail-radius', type=float, default=80.0, help='full TerrainGen detail outside this')
    p.add_argument('--pad-detail', type=float, default=0.5,
                   help='strength of the small-scale relief laid over the pad (0: glassy pad)')
    p.add_argument('--pad-max-crater', type=float, default=5.0, help='largest crater on the pad, m')
    p.add_argument('--pad-max-boulder', type=float, default=0.2, help='largest pebble on the pad, m')
    p.add_argument('--model-radius', type=float, default=300.0,
                   help='boulder models out to this radius are rigid rocks; farther ones are baked as domes')
    p.add_argument('--center', type=float, nargs=2, default=(0.0, 0.0))
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--max-crater', type=float, default=80.0, help='largest crater diameter, m')
    p.add_argument('--crater-density', type=float, default=1.0, help='old crater density as a multiple of Trask equilibrium')
    p.add_argument('--fresh-density', type=float, default=0.5, help='fresh crater density as a multiple of Trask equilibrium')
    p.add_argument('--rms-slope', type=float, default=0.08,
                   help='RMS slope of the fine roughness over 0.25 m (TerrainGen default 0.15)')
    p.add_argument('--max-boulder', type=float, default=2.5, help='largest boulder diameter, m')
    p.add_argument('--model-boulder', type=float, default=0.5,
                   help='boulders this wide or wider are rigid rock models rather than relief, m')
    p.add_argument('--keep-work', default=None, help='keep TerrainGen inputs and outputs here')
    p.add_argument('--backend', default='auto')
    args = p.parse_args()

    exe = os.environ.get('TERRAINGEN') or shutil.which('terraingen')
    if not exe:
        p.error('terraingen not found: put it on PATH or set TERRAINGEN')

    base = read_png16(args.src, *args.src_range)
    n_src = base.shape[0]
    dx_src = WORLD / (n_src - 1)

    scratch = None if args.keep_work else tempfile.TemporaryDirectory(prefix='lunar_site_')
    work = args.keep_work or scratch.name
    os.makedirs(work, exist_ok=True)
    base_tif = os.path.join(work, 'base.tif')
    write_geotiff(base_tif, base, -WORLD / 2 - dx_src / 2, WORLD / 2 + dx_src / 2, dx_src)

    global BOULDER_STYLES
    BOULDER_STYLES = boulder_styles()
    config, n_out = site_config('base.tif', args)
    cfg_path = os.path.join(work, 'site.json')
    with open(cfg_path, 'w') as f:
        json.dump(config, f, indent=2)
    print('terraingen: %d x %d at %.3f m' % (n_out, n_out, args.pixel_size), flush=True)
    subprocess.run([exe, cfg_path, '--backend', args.backend, '--log-level', 'warning'], check=True)

    pad_detail = np.zeros((n_out, n_out))
    if args.pad_detail > 0:
        flat_tif = os.path.join(work, 'flat.tif')
        write_geotiff(flat_tif, np.zeros_like(base), -WORLD / 2 - dx_src / 2, WORLD / 2 + dx_src / 2, dx_src)
        pad_cfg = os.path.join(work, 'pad.json')
        with open(pad_cfg, 'w') as f:
            json.dump(pad_config('flat.tif', args), f, indent=2)
        print('terraingen: pad detail', flush=True)
        subprocess.run([exe, pad_cfg, '--backend', args.backend, '--log-level', 'warning'], check=True)
        pad_bands, _ = read_geotiff(os.path.join(work, 'pad_heights.tif'))
        pad_detail = pad_bands[0].astype(np.float64)
        pad_detail = (pad_detail - np.median(pad_detail)) * args.pad_detail

    bands, (x0, y0, sx, sy) = read_geotiff(os.path.join(work, 'heights.tif'))
    heights = bands[0].astype(np.float64)
    if heights.shape != (n_out, n_out):
        sys.exit('heights are %s, expected %d x %d' % (heights.shape, n_out, n_out))
    if abs(x0 + WORLD / 2 + sx / 2) > 1e-6 * WORLD:
        sys.exit('heights grid starts at %.4f, expected %.4f' % (x0, -WORLD / 2 - sx / 2))

    src_idx = np.linspace(0, n_src - 1, n_out)
    i0 = np.clip(np.floor(src_idx).astype(int), 0, n_src - 2)
    t = src_idx - i0
    rows = base[i0] * (1 - t)[:, None] + base[i0 + 1] * t[:, None]
    graded = rows[:, i0] * (1 - t)[None, :] + rows[:, i0 + 1] * t[None, :]

    w = pad_weight(n_out, args.center, args.pad_radius, args.detail_radius)
    site = w * (graded + pad_detail) + (1 - w) * heights

    protos, nodes = read_boulder_models(os.path.join(work, 'boulders.gltf'))
    cx, cy = args.center
    near = []
    for node in nodes:
        r = math.hypot(node[1][0] - cx, node[1][1] - cy)
        if args.detail_radius + 3.0 <= r <= args.model_radius:
            near.append(node)
    far = []
    with open(os.path.join(work, 'boulders.csv')) as f:
        cols = f.readline().strip().split(',')
        ix, iy, idia, ih, ib, im = (cols.index(k) for k in ('x', 'y', 'diameter', 'height', 'burial', 'model'))
        for line in f:
            v = line.split(',')
            if v[im] != '1':
                continue
            x, y = float(v[ix]), float(v[iy])
            if math.hypot(x - cx, y - cy) > args.model_radius:
                far.append((x, y, float(v[idia]), float(v[ih]), float(v[ib])))
    bake_domes(site, far, n_out)
    write_boulders(args.out + '_boulders.txt', protos, near)
    print('boulders: %d rigid models within %.0f m, %d baked as domes beyond' % (len(near), args.model_radius, len(far)))

    hmin = float(np.floor(site.min() - 1.0))
    hmax = float(np.ceil(site.max() + 1.0))
    write_png16(args.out + '.png', site, hmin, hmax)

    albedo_bands, _ = read_geotiff(os.path.join(work, 'albedo.tif'))
    albedo = albedo_bands[0] if albedo_bands.shape[0] == 1 else albedo_bands[:3].mean(axis=0)
    albedo_scale = 0.25
    a8 = np.clip(np.round(albedo / albedo_scale * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(a8).save(args.out + '_albedo.png', optimize=True)

    meta = {
        'source': os.path.basename(args.src),
        'size_m': WORLD,
        'pixels': n_out,
        'pixel_size_m': args.pixel_size,
        'height_min_m': hmin,
        'height_max_m': hmax,
        'albedo_pixels': int(albedo.shape[0]),
        'albedo_scale': albedo_scale,
        'albedo_mean': float(albedo.mean()),
        'pad_radius_m': args.pad_radius,
        'detail_radius_m': args.detail_radius,
        'pad_detail': args.pad_detail,
        'boulder_models': len(near),
        'model_radius_m': args.model_radius,
        'seed': args.seed,
        'terraingen': subprocess.run([exe, '--version'], capture_output=True, text=True).stdout.strip(),
    }
    with open(args.out + '.json', 'w') as f:
        json.dump(meta, f, indent=2)
        f.write('\n')
    shift = np.abs(site - graded)
    pad = shift[w > 0.999]
    print('heights %.2f..%.2f m, mean |detail| outside pad %.3f m, pad relief rms %.3f m, max %.3f m'
          % (site.min(), site.max(), float(shift[w < 1e-6].mean()), float(np.sqrt((pad ** 2).mean())), float(pad.max())))
    print('wrote %s.png, %s_albedo.png, %s.json' % (args.out, args.out, args.out))

if __name__ == '__main__':
    main()
