"""Camera-only shutter integration for Mitsuba 3's ordinary path integrator.

The built-in perspective implementation is final. This Sensor delegates its
projection to that implementation, then moves each ray at its sampled time.
See mitsuba3 v3.9.1 src/sensors/perspective.cpp and src/render/integrator.cpp.
Geometry and emitters must remain static during an exposure. Lens ghosting and
moving-geometry blur are deliberately outside this first implementation.
"""

import numpy as np
from scipy.spatial.transform import Rotation

_REGISTERED = set()


def register_sensors():
    """Register the moving perspective sensor and geometric coverage pass."""
    import drjit as dr
    import mitsuba as mi

    if mi.variant() in _REGISTERED:
        return

    class MovingPerspectiveSensor(mi.Sensor):
        """Sample a pinhole camera translated and rotated over one shutter."""

        def __init__(self, props):
            """Read two rigid control poses and preserve standard intrinsics."""
            opening = float(props.get('shutter_open', 0.))
            duration = float(props.get('shutter_open_time', 0.))
            if not np.isfinite(opening) or not np.isfinite(duration) or duration < 0:
                raise ValueError('Shutter opening and nonnegative duration must be finite')
            # The public plugin accepts duration; Mitsuba's base uses end time.
            props['shutter_close'] = opening + duration
            super().__init__(props)
            self.start = props.get('to_world_start', mi.ScalarTransform4f())
            self.end = props.get('to_world_end', self.start)
            self._set_trajectory()
            projection = {'type': 'perspective', 'film': self.film(),
                          'sampler': self.sampler(), 'to_world': mi.ScalarTransform4f()}
            for key in ('fov', 'fov_axis', 'focal_length', 'near_clip', 'far_clip',
                        'principal_point_offset_x', 'principal_point_offset_y', 'srf'):
                if key in props:
                    projection[key] = props.get(key)
            self.projection = mi.load_dict(projection)
            self.m_needs_sample_2 = self.projection.needs_sample_2()
            self.m_needs_sample_3 = self.projection.needs_sample_3()

        def _set_trajectory(self):
            """Validate rigid endpoints and store shortest-path quaternions."""
            matrices = [np.asarray(p.matrix, dtype=float) for p in (self.start, self.end)]
            for matrix in matrices:
                r = matrix[:3, :3]
                if (not np.all(np.isfinite(matrix))
                        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
                        or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                        or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
                    raise ValueError('Camera control poses must be finite rigid transforms')
            q0, q1 = [Rotation.from_matrix(m[:3, :3]).as_quat() for m in matrices]
            if np.dot(q0, q1) < 0:
                q1 = -q1
            self.q0, self.q1 = mi.Quaternion4f(q0), mi.Quaternion4f(q1)
            self.angle = float(np.arccos(np.clip(np.dot(q0, q1), -1., 1.)))
            self.p0, self.p1 = [mi.Point3f(m[:3, 3]) for m in matrices]

        def _pose(self, time):
            """Evaluate translation and SLERP at the integrator's ray time."""
            duration = self.shutter_open_time()
            u = dr.clip((time - self.shutter_open()) / duration, 0., 1.) if duration > 0 else mi.Float(0.)
            if self.angle < 1e-5:
                rotation = (1-u)*self.q0 + u*self.q1
            else:
                rotation = (dr.sin((1-u)*self.angle)*self.q0 + dr.sin(u*self.angle)*self.q1)/np.sin(self.angle)
            # GPU sine approximations can perturb SLERP's norm at small angles.
            # A nonunit quaternion introduces a false cross-axis image shift.
            return dr.normalize(rotation), (1-u)*self.p0 + u*self.p1

        @staticmethod
        def _rotate(q, vector):
            """Apply a unit quaternion with variant-local vector operations."""
            axis = mi.Vector3f(q.x, q.y, q.z)
            return vector + 2*dr.cross(axis, dr.cross(axis, vector) + q.w*vector)

        def sample_ray(self, time, sample1, sample2, sample3, active=True):
            """Move a standard perspective ray, retaining its spectral weight."""
            ray, weight = self.projection.sample_ray(time, sample1, sample2, sample3, active)
            rotation, position = self._pose(time)
            ray.o = self._rotate(rotation, ray.o) + position
            ray.d = self._rotate(rotation, ray.d)
            return ray, weight

        def sample_ray_differential(self, time, sample1, sample2, sample3, active=True):
            """Move the primary and differential rays at the same shutter time."""
            ray, weight = self.projection.sample_ray_differential(time, sample1, sample2, sample3, active)
            rotation, position = self._pose(time)
            # Differentials share time and aperture sample; only pixel varies.
            for name in ('o', 'o_x', 'o_y'):
                setattr(ray, name, self._rotate(rotation, getattr(ray, name)) + position)
            for name in ('d', 'd_x', 'd_y'):
                setattr(ray, name, self._rotate(rotation, getattr(ray, name)))
            return ray, weight

        def bbox(self):
            """Bound the pinhole's path for Mitsuba's endpoint interface."""
            box = mi.ScalarBoundingBox3f()
            for pose in (self.start, self.end):
                box.expand(mi.ScalarPoint3f(np.asarray(pose.matrix)[:3, 3]))
            return box

        def to_string(self):
            """Describe the sensor in renderer diagnostics."""
            return 'MovingPerspectiveSensor[two rigid poses, global shutter]'

    class AsteroidCoverageIntegrator(mi.SamplingIntegrator):
        """Measure exposure-averaged geometric occupancy, excluding the sky."""

        def __init__(self, props):
            """Initialize the independent truth pass."""
            super().__init__(props)

        def sample(self, scene, sampler, ray, medium=None, active=True):
            """Return one for a mesh intersection, including unlit surfaces."""
            hit = scene.ray_intersect(ray, active=active).is_valid()
            return mi.Spectrum(dr.select(hit, 1., 0.)), mi.Bool(True), []

    mi.register_sensor('moving_perspective', MovingPerspectiveSensor)
    mi.register_integrator('asteroid_coverage', AsteroidCoverageIntegrator)
    _REGISTERED.add(mi.variant())
