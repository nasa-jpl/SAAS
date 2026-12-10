"""Reproduce the Mitsuba camera report without constructing a flyby mission.

Run with ``python -m asteroid_flyby_syssim.study.opnav.render_validation``.
The motion reference uses ordinary sharp perspective renders, independently
integrated in time. No geometry is perturbed and no learner is fitted here.
"""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import imageio.v3 as iio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.spatial.transform import Rotation

from ...nodes.imaging.assets import BODY_SPLITS, surface_albedo
from ...nodes.imaging.camera import CameraConfig, MitsubaCamera, camera_pose, interpolate_pose
from ...nodes.imaging.opnav import ClassicalOpNav

CONSOLE = Console()


def centroid(image):
    """Compute an unthresholded radiance centroid for renderer comparisons."""
    weights = image.mean(axis=2) if image.ndim == 3 else image
    y, x = np.indices(weights.shape)
    total = max(float(weights.sum()), 1e-30)
    return np.array([(x*weights).sum()/total, (y*weights).sum()/total])


def compare(image, reference):
    """Measure total flux, centroid and relative pixel discrepancy."""
    return {'flux_relative_error': float(abs(image.sum()-reference.sum())/max(reference.sum(), 1e-30)),
            'centroid_error_pixels': float(np.linalg.norm(centroid(image)-centroid(reference))),
            'relative_l2_error': float(np.linalg.norm(image-reference)/max(np.linalg.norm(reference), 1e-30))}


def sharp_average(camera, scene, start, end, samples, spp, seed):
    """Integrate standard perspective snapshots at uniform midpoint times."""
    images = []
    for index in range(samples):
        pose = interpolate_pose(start, end, (index+.5)/samples)
        sensor = camera.mi.load_dict(camera.sensor_dict(pose))
        image = np.array(camera.mi.render(scene, sensor=sensor, spp=spp, seed=seed+index))
        images.append(np.fliplr(image))
    return np.mean(images, axis=0)


def display(image, scale):
    """Use one explicit display scale, leaving saved scientific arrays linear."""
    return (255*np.sqrt(np.clip(image/max(scale, 1e-30), 0, 1))).astype(np.uint8)


def motion_validation(directory, asset, variant):
    """Compare six camera trajectories with converged sharp-render averages."""
    cfg = CameraConfig(width=96, height=72, fov_deg=8., starfield=False, detector_noise=False,
                       albedo_contrast=.7, spin_phase_deg=55., spp=128, variant=variant,
                       principal_point=(43., 33.))
    camera = MitsubaCamera('Eros', cfg, asset=asset)
    distance = cfg.fx*2*asset.radius_m/42.
    start = camera_pose([-distance, 0, 0], [1, 0, 0, 0])
    sun, duration = [-.7, .6, .3], .2
    trajectories = {
        'stationary': ([0, 0, 0], [0, 0, 0]),
        'translation': ([distance*.02, -distance*8/cfg.fx, 0], [0, 0, 0]),
        'pitch_yaw': ([0, 0, 0], [0, 4/cfg.fx, 8/cfg.fx]),
        'roll': ([0, 0, 0], [.3, 0, 0]),
        'combined': ([distance*.02, -distance*5/cfg.fx, 0], [.15, 3/cfg.fx, 4/cfg.fx]),
        'boundary_crossing': ([0, -distance*50/cfg.fx, 0], [0, 0, 0]),
    }
    results, panels = [], []
    for index, (name, (translation, rotation)) in enumerate(trajectories.items()):
        begun = time.perf_counter()
        q = Rotation.from_rotvec(rotation).as_quat()[[3, 0, 1, 2]]
        end = camera_pose(start[:3, 3]+translation, q)
        scene = camera.build_scene(camera.sensor_dict(start), sun, 0.)
        coarse = sharp_average(camera, scene, start, end, 32, 128, 10000+index*1000)
        samples = 64
        reference = sharp_average(camera, scene, start, end, samples, 128, 20000+index*1000)
        convergence = compare(reference, coarse)
        while (convergence['flux_relative_error'] > .01 or convergence['centroid_error_pixels'] > .1) and samples < 256:
            samples *= 2
            refined = sharp_average(camera, scene, start, end, samples, 128, 30000+index*1000)
            convergence, reference = compare(refined, reference), refined
        spp = 4096
        moving = camera.mi.load_dict(camera.sensor_dict(start, end, duration))
        replicas = [np.fliplr(np.array(camera.mi.render(scene, sensor=moving, spp=spp, seed=500+index*10+k))) for k in range(3)]
        measured = np.mean(replicas, axis=0)
        error = compare(measured, reference)
        passed = (convergence['flux_relative_error'] <= .01 and convergence['centroid_error_pixels'] <= .1
                  and error['flux_relative_error'] <= .02 and error['centroid_error_pixels'] <= .2)
        record = dict(case=name, **error, reference_convergence=convergence, reference_samples=samples,
                      reference_spp=128, custom_spp=spp, custom_seeds=3, passed=bool(passed),
                      config=asdict(cfg), sun_direction=sun, exposure_s=duration,
                      centroid_std_pixels=float(np.std([centroid(x) for x in replicas], axis=0).max()),
                      seconds=time.perf_counter()-begun)
        results.append(record)
        sharp = camera.render_sharp(start, sun, spp=512)
        np.savez_compressed(directory/f'motion-{name}.npz', sharp=sharp, custom=measured, reference=reference,
                            replicas=np.stack(replicas), start=start, end=end, exposure_s=duration)
        panels.append((name, sharp, measured, reference))
        CONSOLE.print(f"Motion {name}: {'[green]PASS[/green]' if passed else '[red]FAIL[/red]'} "
                      f"flux={error['flux_relative_error']:.3%}, centroid={error['centroid_error_pixels']:.4f} px")
    fig, axes = plt.subplots(len(panels), 4, figsize=(12, 13))
    for row, (name, sharp, moving, reference) in enumerate(panels):
        scale = float(np.max(sharp))
        for col, (label, image) in enumerate((('Sharp start', sharp), ('Custom shutter', moving),
                                            ('Sharp-render average', reference), ('Absolute difference ×10', abs(moving-reference)*10))):
            axes[row, col].imshow(display(image, scale))
            axes[row, col].set_title(f'{name}\n{label}', fontsize=9)
            axes[row, col].axis('off')
    fig.tight_layout()
    fig.savefig(directory/'motion-comparison.png', dpi=140)
    plt.close(fig)
    return results


def body_gallery(directory, body, variant, splits):
    """Render controlled conditions and a short sequence for one held-out body."""
    begun = time.perf_counter()
    cfg = CameraConfig(width=256, height=192, fov_deg=2., exposure_s=.005,
                       albedo_contrast=.7, spin_phase_deg=55., spp=128, variant=variant,
                       asset_directory=str(directory/'assets'))
    camera = MitsubaCamera(body, cfg)
    np.savez_compressed(directory/'assets'/f'{body.lower()}-geometry.npz',
                        vertices_m=camera.vertices, faces=camera.faces, normals=camera.normals)
    startup = time.perf_counter()-begun
    distance = cfg.fx*2*camera.asset.radius_m/(.65*cfg.image_height)
    cases = [('uniform', 30., 0., 1., 0., 0.), ('textured', 30., .7, 1., 0., 0.),
             ('crescent', 130., .7, 1., 0., 0.), ('dark', 180., .7, 1., 0., 0.),
             ('sharp', 60., .7, 1., 0., 0.), ('slew', 60., .7, 1., 0., 8.),
             ('partial', 60., .7, 1., .46*cfg.width, 0.), ('distant', 60., .7, 4., 0., 0.)]
    images, rows = [], []
    for name, phase, contrast, range_factor, offset, smear in cases:
        position = np.array([-distance*range_factor, -offset*distance/cfg.fx, 0.])
        sun = [-np.cos(np.deg2rad(phase)), np.sin(np.deg2rad(phase)), 0.]
        rate = [0., 0., smear/cfg.fx/cfg.exposure_s]
        camera.albedos = surface_albedo(camera.vertices, cfg.albedo, contrast, cfg.surface_seed)
        stamp = time.perf_counter()
        frame, truth = camera.expose(position, [1, 0, 0, 0], [0, 0, 0], rate, sun, 2.)
        elapsed = time.perf_counter()-stamp
        estimate = ClassicalOpNav(cfg).process(frame, [1, 0, 0, 0], rate, sun)
        bearing = -position/np.linalg.norm(position)
        angle = float(np.arctan2(np.linalg.norm(np.cross(estimate.bearing_i, bearing)), np.dot(estimate.bearing_i, bearing)))
        row = {'body': body, 'case': name, 'phase_deg': phase, 'albedo_contrast': contrast,
               'range_m': float(np.linalg.norm(position)), 'camera_rate_rad_s': rate,
               'valid': bool(estimate.valid), 'reason': estimate.reason,
               'los_error_arcsec': float(np.rad2deg(angle)*3600) if estimate.valid else None,
               'coverage': truth.coverage, 'smear_pixels': truth.smear_pixels,
               'snr': truth.signal_to_noise, 'saturated_fraction': truth.saturation_fraction,
               'sharpness': estimate.sharpness, 'seconds': elapsed}
        rows.append(row)
        pixels = display(frame.image_e, cfg.full_well_e)
        images.append(pixels)
        iio.imwrite(directory/f'{body.lower()}-{name}.png', pixels)
        np.savez_compressed(directory/f'{body.lower()}-{name}.npz', linear_rgb=camera.last_linear_rgb,
                            electrons=frame.image_e, mask=truth.mask, occupancy=truth.occupancy,
                            depth_m=truth.depth_m, normals_i=truth.normals_i, position=position,
                            sun_direction=sun, epoch_s=truth.epoch_s)
    fig, axes = plt.subplots(2, 4, figsize=(14, 8))
    # Fixed caption margins keep every body's two-line labels visible.
    fig.subplots_adjust(left=.01, right=.99, bottom=.025, top=.89, wspace=.03, hspace=.24)
    for ax, image, row in zip(axes.ravel(), images, rows):
        ax.imshow(image, cmap='gray', vmin=0, vmax=255)
        error_text = f"{row['los_error_arcsec']:.1f} arcsec" if row['valid'] else 'unavailable'
        ax.set_title(f"{row['case']} | phase {row['phase_deg']:.0f}°\nLOS {error_text} | valid={row['valid']}", fontsize=10)
        ax.axis('off')
    fig.suptitle(f'{body} — {splits[body]} body; one shared electron display scale')
    fig.savefig(directory/f'{body.lower()}-gallery.png', dpi=140)
    plt.close(fig)
    sequence, sequence_rows, sequence_electrons, sequence_radiance = [], [], [], []
    camera.albedos = surface_albedo(camera.vertices, cfg.albedo, .7, cfg.surface_seed)
    processor = ClassicalOpNav(cfg)
    for index, u in enumerate(np.linspace(0, 1, 16)):
        cfg.spin_phase_deg = 35+40*u
        position = np.array([-distance*(1.3-.5*u), 0., 0.])
        phase = 30+90*u
        sun = [-np.cos(np.deg2rad(phase)), np.sin(np.deg2rad(phase)), 0.]
        frame, truth = camera.expose(position, [1, 0, 0, 0], [0, 0, 0], [0, 0, 0], sun, 2*(index+1))
        result = processor.process(frame, [1, 0, 0, 0], [0, 0, 0], sun)
        sequence.append(display(frame.image_e, cfg.full_well_e))
        sequence_electrons.append(frame.image_e)
        sequence_radiance.append(camera.last_linear_rgb)
        sequence_rows.append({'time_s': frame.time_s, 'phase_deg': phase, 'spin_phase_deg': cfg.spin_phase_deg,
                              'range_m': float(np.linalg.norm(position)), 'valid': bool(result.valid),
                              'centroid_pixels': result.centroid_pixels})
    iio.imwrite(directory/f'{body.lower()}-sequence.gif', np.stack(sequence), duration=150, loop=0)
    np.savez_compressed(directory/f'{body.lower()}-sequence.npz', display_frames=np.stack(sequence),
                        electrons=np.stack(sequence_electrons), linear_rgb=np.stack(sequence_radiance))
    cfg.spin_phase_deg = 55.
    by_case = {row['case']: row for row in rows}
    checks = {'uniform_detected': by_case['uniform']['valid'],
              'dark_rejected': not by_case['dark']['valid'],
              'partial_coverage_reduced': by_case['partial']['coverage'] < .95,
              'slew_increases_smear': by_case['slew']['smear_pixels'] > by_case['sharp']['smear_pixels']+1,
              'slew_reduces_sharpness': by_case['slew']['sharpness'] < by_case['sharp']['sharpness']}
    metadata = dict(camera.asset.metadata, config=asdict(cfg), startup_seconds=startup, cases=rows, checks=checks,
                    split=splits[body],
                    sequence=sequence_rows, starfield=str(camera.sky_path),
                    starfield_sha256=hashlib.sha256(camera.sky_path.read_bytes()).hexdigest())
    CONSOLE.print(f'[green]{body}[/green]: eight scenes and 16-frame sequence complete')
    return metadata, camera.asset


def starfield_validation(directory, asset, variant):
    """Show catalog stars and independently check inertial direction/occlusion."""
    cfg = CameraConfig(width=256, height=192, fov_deg=24., exposure_s=.1,
                       starfield=True, asset_directory=str(directory/'assets'), spp=256, variant=variant)
    camera = MitsubaCamera('Eros', cfg, asset=asset)
    # Point near the bright-star-rich Orion field; the asteroid remains off axis.
    ra, dec = np.deg2rad([83., 0.])
    forward = np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    right = np.cross([0., 0., 1.], forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    q = Rotation.from_matrix(np.column_stack((forward, right, up))).as_quat()[[3, 0, 1, 2]]
    position = -forward*asset.radius_m*200 - right*asset.radius_m*30
    frame, _ = camera.expose(position, q, [0, 0, 0], [0, 0, 0], [-1, 0, 0], 2.)
    moving, _ = camera.expose(position, q, [0, 0, 0], [0, 0, .3], [-1, 0, 0], 2.)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title in zip(axes, [frame.image_e, moving.image_e], ['Hipparcos field', 'Camera slew: star trails']):
        ax.imshow(display(data, 2000.), cmap='gray', vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(directory/'starfield.png', dpi=140)
    plt.close(fig)
    np.savez_compressed(directory/'starfield.npz', sharp=frame.image_e, blurred=moving.image_e)
    # A controlled RA=0 source must be visible along +X and disappear behind
    # a dark asteroid. This independently detects sky-frame handedness errors.
    sky = np.zeros((128, 256, 3), np.float32)
    sky[63:65, :2] = 1.
    sky[63:65, -2:] = 1.
    sky_path = directory/'assets/ra-zero-control.exr'
    camera.mi.Bitmap(sky).write(str(sky_path))
    control = MitsubaCamera('Eros', replace(cfg, fov_deg=12., starfield_path=str(sky_path),
                                           solar_band_irradiance_w_m2=0., star_flux_w_m2=1.,
                                           detector_noise=False), asset=asset)
    distance = 8*asset.radius_m
    centered = camera_pose([-distance, 0, 0], [1, 0, 0, 0])
    offset = camera_pose([-distance, -3*asset.radius_m, 0], [1, 0, 0, 0])
    occulted = control.render_sharp(centered, [-1, 0, 0], spp=512)
    clear = control.render_sharp(offset, [-1, 0, 0], spp=512)
    area = (slice(80, 112), slice(110, 146))
    ratio = float(occulted[area].sum()/max(clear[area].sum(), 1e-20))
    center_error = float(np.linalg.norm(centroid(clear)-np.asarray(cfg.center_pixels)))
    return {'occluded_to_clear_center_signal': ratio, 'known_star_centroid_error_pixels': center_error,
            'passed': bool(ratio < .05 and center_error < 1.),
            'map_resolution': [4096, 2048], 'map_longitude_step_deg': 360/4096,
            'star_flux_w_m2': cfg.star_flux_w_m2}


def write_report(directory, manifest):
    """Write the human-readable assessment and machine-readable evidence."""
    motions, bodies = manifest['motion'], manifest['bodies']
    passed = (all(row['passed'] for row in motions) and manifest['stars']['passed']
              and all(all(data['checks'].values()) for data in bodies.values())
              and not any(manifest.get('tests', {}).get(key, 0) for key in ('failures', 'errors')))
    manifest['passed'] = passed
    partition_text = ', '.join(f"{body}/{data['split']}" for body, data in bodies.items())
    lines = ['# Mitsuba asteroid-imaging validation', '',
             f"Renderer checks: **{'PASS' if passed else 'FAIL'}**. This is a rendering and centroid-measurement milestone; no navigation recovery or learning is evaluated.", '',
             f"Backend: `{manifest['variant']}`. Total run: {manifest['seconds']:.1f} s. Geometry is unchanged. Future body partitions: {partition_text}.", '',
             '## Camera motion blur', '',
             'The custom sensor samples camera pose inside each shutter. Geometry, Sun and stars stay static during an exposure. The independent reference averages ordinary perspective renders along the same two-pose trajectory. All comparisons use linear radiance before detector noise or display mapping.', '',
             '| Trajectory | Flux error | Centroid error (px) | Relative L2 | Reference times | Result |',
             '| --- | ---: | ---: | ---: | ---: | --- |']
    for row in motions:
        lines.append(f"| {row['case']} | {row['flux_relative_error']:.3%} | {row['centroid_error_pixels']:.4f} | {row['relative_l2_error']:.3%} | {row['reference_samples']} | {'PASS' if row['passed'] else 'FAIL'} |")
    lines += ['', 'Acceptance requires reference convergence within 1% flux and 0.1 px, then custom/reference agreement within 2% flux and 0.2 px. Three independent custom seeds quantify Monte Carlo variability in the manifest. Relative L2 is diagnostic, not a hidden additional gate.', '',
              '![Motion comparison](motion-comparison.png)', '', '## Unmodified body models', '']
    for body, data in bodies.items():
        lines += [f'### {body}: {data["split"]}', '',
                  f"Source: [{data['dataset']}]({data['source']}); degree {data['lmax']}, {data['vertices']:,} vertices and {data['triangles']:,} triangles. Native dataset axes and metres are retained. Only orientation and albedo vary. Load time: {data['startup_seconds']:.2f} s.", '',
                  f'![{body} conditions]({body.lower()}-gallery.png)', '',
                  '| Condition | OpNav valid | LOS error (arcsec) | Coverage | Smear (px) | SNR | Saturated | Render (s) |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for row in data['cases']:
            error_text = f"{row['los_error_arcsec']:.2f}" if row['valid'] else 'unavailable'
            lines.append(f"| {row['case']} | {row['valid']} | {error_text} | {row['coverage']:.3f} | {row['smear_pixels']:.2f} | {row['snr']:.1f} | {row['saturated_fraction']:.2%} | {row['seconds']:.3f} |")
        lines += ['', 'Physical checks: '+', '.join(f"{name}={'PASS' if ok else 'FAIL'}" for name, ok in data['checks'].items())+'.', '',
                  f'![{body} sequence]({body.lower()}-sequence.gif)', '']
    lines += ['The processor receives electron-valued images and instrument calibration only. Its spherical photocenter correction can remain biased on a healthy irregular body; `valid` is the existing measurement gate, not a certificate of low LOS error. The sharp/slew panels hold phase and appearance fixed. Sequence samples belong to their body partition, never to separate random frame splits.', '',
              '![Measurement error and matched slew effect](measurement-metrics.png)', '',
              '## Starfield and detector', '', '![Catalog stars and slew](starfield.png)', '',
              f"The independent known-direction/occultation check {'passed' if manifest['stars']['passed'] else 'failed'}: center error {manifest['stars']['known_star_centroid_error_pixels']:.3f} px and occulted/clear central signal {manifest['stars']['occluded_to_clear_center_signal']:.4f}.", '',
              'The Hipparcos map stores linear magnitude-derived flux with texel solid-angle normalization. Its 4096×2048 sampling corresponds to 0.0879° longitude per texel; it is a finite-resolution background, not a precision star-tracker model. The absolute band flux is an explicit research assumption. The star panel uses a separate declared display scale of 2000 electrons; body panels use 30000 electrons. Saved NPZ arrays remain linear.', '',
              'Detector conversion applies aperture etendue, throughput, photon energy and exposure once, followed by PSF, shot/read noise and saturation. Rendering Monte Carlo noise is distinct from detector noise. Midpoint depth/normals and exposure occupancy are evaluation products, never navigation inputs.', '',
              '## Reproduce and inspect', '',
              '```bash', f'conda run --no-capture-output -n saas python -B -m asteroid_flyby_syssim.study.opnav.render_validation --output {directory} --variant {manifest["variant"]}', '```', '',
              '[Full manifest and metrics](manifest.json). Each case has a PNG and a compressed NPZ with the rendered radiance, measured electrons and evaluation buffers; motion cases also save independent replicas and control poses. The manifest includes configurations, seeds, source hashes and file checksums.', '',
              'The initial renderer uses two rigid camera control poses, square pixels, diffuse reflectance and a global shutter. Asteroid rotation updates between frames. Lens flare, moving-geometry blur, mission-calibrated reflectance, feature tracking, NSP training and performance optimization are deferred. Legacy wheel-jitter attribution and motion-contrast science scores are unavailable rather than assigned perfect quality.', '']
    if manifest.get('tests'):
        tests = manifest['tests']
        lines += ['## Package regression checks', '',
                  f"{tests['tests']} tests, {tests['failures']} failures, {tests['errors']} errors and {tests['skipped']} skipped. [JUnit evidence](tests.xml).", '']
    # Plot measured error and a matched blur contrast without inventing an
    # operational reliability threshold that the navigation study has not set.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for body, data in bodies.items():
        cases = data['cases']
        axes[0].plot([r['case'] for r in cases], [r['los_error_arcsec'] if r['valid'] else np.nan for r in cases], 'o-', label=body)
        pair = {r['case']: r for r in cases}
        axes[1].bar(body, pair['slew']['sharpness']/max(pair['sharp']['sharpness'], 1e-20))
    axes[0].set(yscale='log', ylabel='LOS error of accepted measurement (arcsec)')
    axes[0].tick_params(axis='x', rotation=35)
    axes[0].legend()
    axes[1].axhline(1., color='gray', linestyle='--')
    axes[1].set(ylabel='Sharpness with slew / matched sharp image', ylim=(0, 1.2))
    fig.savefig(directory/'measurement-metrics.png', dpi=140)
    plt.close(fig)
    (directory/'REPORT.md').write_text('\n'.join(lines))
    manifest['artifacts'] = {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in directory.rglob('*') if p.is_file() and p.name != 'manifest.json'}
    (directory/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))


def main():
    """Generate all named-body products and fail visibly if validation fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/mnt/data1/saas-workdir/reports/opnav-rendering')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    parser.add_argument('--variant', default='cuda_ad_rgb')
    parser.add_argument('--train-body', choices=tuple(BODY_SPLITS), default='Ceres')
    parser.add_argument('--validation-body', choices=tuple(BODY_SPLITS), default='Vesta')
    parser.add_argument('--test-body', choices=tuple(BODY_SPLITS), default='Eros')
    parser.add_argument('--test-results', type=Path, help='Optional pytest JUnit XML to preserve with the report')
    args = parser.parse_args()
    splits = dict(zip((args.train_body, args.validation_body, args.test_body), ('train', 'validation', 'test')))
    if len(splits) != 3:
        parser.error('Training, validation and testing must use three distinct bodies')
    args.output.mkdir(parents=True, exist_ok=True)
    begun = time.perf_counter()
    bodies = {}
    for body in BODY_SPLITS:
        bodies[body], asset = body_gallery(args.output, body, args.variant, splits)
    motion = motion_validation(args.output, asset, args.variant)
    stars = starfield_validation(args.output, asset, args.variant)
    manifest = {'variant': args.variant, 'bodies': bodies, 'motion': motion, 'stars': stars,
                'seconds': time.perf_counter()-begun,
                'versions': {name: importlib.metadata.version(name) for name in ('mitsuba', 'drjit', 'numpy', 'scipy')},
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'imaging_sources': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (Path(__file__).parents[2]/'nodes/imaging').glob('*.py')}}
    if args.test_results:
        suites = ET.parse(args.test_results).getroot().iter('testsuite')
        counts = {key: 0 for key in ('tests', 'failures', 'errors', 'skipped')}
        for suite in suites:
            for key in counts:
                counts[key] += int(suite.get(key, 0))
        manifest['tests'] = counts
        shutil.copyfile(args.test_results, args.output/'tests.xml')
    write_report(args.output, manifest)
    table = Table(title='Mitsuba rendering validation')
    table.add_column('Product')
    table.add_column('Result')
    table.add_row('Three unmodified body galleries', 'complete')
    table.add_row('Camera motion reference', 'PASS' if all(x['passed'] for x in motion) else 'FAIL')
    table.add_row('Star direction / occultation', 'PASS' if stars['passed'] else 'FAIL')
    CONSOLE.print(table)
    CONSOLE.print(f'Report: {args.output / "REPORT.md"}')
    return 0 if manifest['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
