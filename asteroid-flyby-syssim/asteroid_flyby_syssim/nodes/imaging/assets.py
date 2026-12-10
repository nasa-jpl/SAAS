"""Unmodified Ceres, Vesta and Eros shape assets for optical experiments.

Named meshes retain the original renderer's degree-180 shape expansion and
Fibonacci sampling. Their numerical tessellation is not domain randomization.
PDS plates preserve concavities and supplied connectivity. Appearance can vary
without changing vertices, and every representation of a body shares its split.
"""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial import ConvexHull

from ...cache import cache_dir

BODY_SPLITS = {'Ceres': 'train', 'Vesta': 'validation', 'Eros': 'test'}
SHAPE_DATASETS = {'Ceres': 'DLR_SPG_shape', 'Vesta': 'DLR_SPG_shape', 'Eros': 'NLR_shape'}
SHAPE_SOURCES = {
    'Ceres': 'https://doi.org/10.5281/zenodo.10820608',
    'Vesta': 'https://doi.org/10.5281/zenodo.10820681',
    'Eros': 'https://doi.org/10.5281/zenodo.10820812',
}


@dataclass
class ShapeAsset:
    """Body-fixed SI mesh and provenance, used only by the rendering plant."""
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    metadata: dict
    texcoords: np.ndarray | None = None

    @property
    def radius_m(self):
        """Return a conservative origin-centered bounding radius."""
        return float(np.linalg.norm(self.vertices, axis=1).max())


def mesh_normals(vertices, faces, orient_radially=False):
    """Compute smooth normals without flattening concavities or changing shape."""
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int32).copy()
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.all(np.isfinite(vertices)) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Expected finite XYZ vertices and valid triangle indices')
    triangle = vertices[faces]
    normals = np.cross(triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0])
    signed = np.einsum('ij,ij->i', normals, triangle.mean(axis=1))
    # Only synthetic hull connectivity needs independent face orientation.
    # Closed imported meshes can have inward radial normals in concavities.
    reverse = signed < 0 if orient_radially else np.full(len(faces), signed.sum() < 0)
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    normals[reverse] *= -1
    smooth = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(smooth, faces[:, k], normals)
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-30)
    return vertices, faces, smooth


@lru_cache(maxsize=6)
def _named_mesh(body, points, lmax):
    """Reuse the old shape cache or load the same public pyshtools dataset."""
    import pyshtools as pysh

    dataset = SHAPE_DATASETS[body]
    old_cache = Path.home()/'.cache/asteroid-flyby-syssim/v1/assets/shape_models'/f'{body.lower()}-{dataset.lower()}-lmax{lmax}-v2.pkl'
    if old_cache.is_file():
        with old_cache.open('rb') as stream:
            grid = pickle.load(stream)['shape_grid']
    else:
        grid = getattr(getattr(pysh.datasets, body), dataset)(lmax=lmax).expand(grid='DH2')
    z = np.linspace(1., -1., points)
    angle = np.arange(points)*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-z*z)
    directions = np.column_stack((r*np.cos(angle), r*np.sin(angle), z))
    data = np.asarray(grid.data)
    # Match the original named-shape tessellation; no shape perturbations.
    lat = np.clip(np.rint(np.arccos(z)/np.pi*(data.shape[0]-1)).astype(int), 0, data.shape[0]-1)
    lon = np.rint((angle % (2*np.pi))/(2*np.pi)*(data.shape[1]-1)).astype(int) % data.shape[1]
    vertices = directions*data[lat, lon, None]
    return mesh_normals(vertices, ConvexHull(directions).simplices, orient_radially=True)


def load_shape(body, path=None, *, points=15000, lmax=180, units='m'):
    """Load named geometry, Thomas/Gaskell PDS plates, or a PLY/OBJ asset.

    Explicit assets may identify another body; its study partition remains
    unassigned until the caller deliberately assigns it.
    """
    if path is None and body not in SHAPE_DATASETS:
        raise ValueError(f'Unknown body {body!r}; choose Ceres, Vesta or Eros')
    texcoords = None
    if path is None:
        vertices, faces, normals = _named_mesh(body, points, lmax)
        metadata = {'body': body, 'source': SHAPE_SOURCES[body], 'dataset': SHAPE_DATASETS[body],
                    'lmax': lmax, 'mesh_points': points, 'input_units': 'm'}
    else:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == '.tab':
            rows = path.read_text().splitlines()
            nv, nf = map(int, rows[0].split())
            vertices = np.loadtxt(rows[1:1+nv], ndmin=2)
            faces = np.loadtxt(rows[1+nv:], dtype=np.int32, ndmin=2)
            if vertices.shape == (nv, 4) and faces.shape == (nf, 4):
                # Gaskell tables include explicit one-based vertex/plate IDs.
                # Remove IDs and translate connectivity; never retessellate.
                if (not np.array_equal(vertices[:, 0], np.arange(1, nv+1))
                        or not np.array_equal(faces[:, 0], np.arange(1, nf+1))):
                    raise ValueError('PDS indexed mesh IDs must be consecutive and one-based')
                vertices, faces = vertices[:, 1:], faces[:, 1:]-1
            if vertices.shape != (nv, 3) or faces.shape != (nf, 3):
                raise ValueError('Malformed PDS plate mesh')
            vertices *= 1000.
            units = 'km'  # Thomas and Gaskell shape tables provide kilometre XYZ.
            normals = None
        elif suffix in ('.ply', '.obj'):
            import mitsuba as mi
            if units not in ('m', 'km'):
                raise ValueError('Mesh units must be m or km')
            mesh = mi.load_dict({'type': suffix[1:], 'filename': str(path)})
            params = mi.traverse(mesh)
            vertices = np.array(params['vertex_positions']).reshape(-1, 3)*(1000. if units == 'km' else 1.)
            faces = np.array(params['faces']).reshape(-1, 3)
            texcoords = np.array(params['vertex_texcoords']).reshape(-1, 2)
            if not len(texcoords):
                texcoords = None
            normals = np.array(params['vertex_normals']).reshape(-1, 3)
            if not len(normals):
                normals = None
        else:
            raise ValueError('Shape assets must be PDS .tab, .ply or .obj')
        vertices, faces, derived = mesh_normals(vertices, faces)
        normals = derived if normals is None else normals
        metadata = {'body': body, 'source': str(path.resolve()), 'input_units': units,
                    'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    digest = hashlib.sha256()
    for array in (vertices, faces):
        digest.update(np.ascontiguousarray(array).tobytes())
    metadata.update({'geometry_sha256': digest.hexdigest(), 'units': 'm',
                     'frame': 'body-fixed, dataset native axes', 'split': BODY_SPLITS.get(body, 'unassigned'),
                     'vertices': len(vertices), 'triangles': len(faces)})
    return ShapeAsset(vertices.copy(), faces.copy(), normals.copy(), metadata, texcoords)


def surface_albedo(vertices, mean, contrast=0., seed=0):
    """Create smooth seeded albedo patches in body coordinates, never geometry."""
    if not 0 <= mean <= 1 or not 0 <= contrast <= 1:
        raise ValueError('Mean albedo and contrast must lie in [0, 1]')
    xyz = vertices/np.linalg.norm(vertices, axis=1).max()
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(12, 3))
    frequencies = rng.uniform(5., 30., (12, 1))
    phases = rng.uniform(0, 2*np.pi, 12)
    patches = np.sin(xyz @ (directions*frequencies).T + phases).mean(axis=1)
    patches /= max(float(np.max(np.abs(patches))), 1e-12)
    return np.clip(mean*(1+contrast*patches), 0., 1.)


def linear_starfield(output_dir=None, resolution=(4096, 2048), magnitude_limit=8.):
    """Generate a linear Hipparcos environment map with conserved star flux.

Relative flux follows 10**(-0.4*magnitude). The camera config supplies its
absolute scale. Texels are solid-angle normalized; this finite map is a
background approximation, not precision star-tracker imagery. Mitsuba writes
EXR directly, so a clipped PNG fallback cannot change the simulation.
    """
    import mitsuba as mi
    from skyfield.data import hipparcos
    from skyfield.api import load

    directory = Path(output_dir) if output_dir is not None else cache_dir('assets', 'starfields')
    directory.mkdir(parents=True, exist_ok=True)
    width, height = resolution
    destination = directory/f'hipparcos-linear-v1-{width}x{height}-mag{magnitude_limit:g}.exr'
    if destination.is_file():
        return destination
    candidates = [Path.home()/'.cache/syssim-smad/hipparcos.dat',
                  Path.home()/'.cache/asteroid-flyby-syssim/v1/sources/skyfield/hipparcos.dat']
    catalog = next((p for p in candidates if p.is_file()), directory/'hipparcos.dat')
    with load.open(hipparcos.URL, filename=str(catalog)) as stream:
        stars = hipparcos.load_dataframe(stream)
    stars = stars.dropna(subset=['ra_degrees', 'dec_degrees', 'magnitude'])
    stars = stars[stars.magnitude <= magnitude_limit]
    # Mitsuba envmap: phi=atan2(x,-z), theta=acos(y). The scene transform
    # maps local -Z to inertial +X (RA=0), +X to +Y, and +Y to +Z (north).
    x = stars.ra_degrees.to_numpy()/360*width-.5
    y = (90-stars.dec_degrees.to_numpy())/180*height-.5
    image = np.zeros((height, width), np.float32)
    flux = 10**(-.4*stars.magnitude.to_numpy())
    for dy in (0, 1):
        for dx in (0, 1):
            ix, iy = np.floor(x).astype(int)+dx, np.floor(y).astype(int)+dy
            weight = (1-np.abs(x-ix))*(1-np.abs(y-iy))
            iy = np.clip(iy, 0, height-1)
            omega = (2*np.pi/width)*(np.cos(np.pi*iy/height)-np.cos(np.pi*(iy+1)/height))
            np.add.at(image, (iy, ix % width), flux*weight/omega)
    mi.Bitmap(np.repeat(image[..., None], 3, axis=2)).write(str(destination))
    return destination
