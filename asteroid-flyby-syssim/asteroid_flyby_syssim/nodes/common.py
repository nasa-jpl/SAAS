"""Shared torch math helpers for asteroid flyby syssim nodes."""

from __future__ import annotations

import numpy as np
import torch


_DEFAULT_DTYPE = torch.float64
_DEFAULT_DEVICE = torch.device("cpu")


def _runtime_constants() -> tuple[torch.Tensor, ...]:
    options = {"dtype": _DEFAULT_DTYPE, "device": _DEFAULT_DEVICE}
    return (
        torch.tensor([1.0, 0.0, 0.0, 0.0], **options),
        torch.tensor([1.0, -1.0, -1.0, -1.0], **options),
        torch.tensor([0.0, 1.0, 0.0], **options),
        torch.tensor([0.0, 0.0, 1.0], **options),
        torch.deg2rad(torch.tensor(55.0, **options)),
    )


def set_torch_runtime(*, device: str | torch.device = "auto", dtype: str | torch.dtype = "float64") -> None:
    """Set default tensor placement for asteroid flyby node math."""
    global _DEFAULT_DEVICE, _DEFAULT_DTYPE, TETRAHEDRAL_WHEEL_AXES, TORQUE_ALLOCATION_MATRIX
    global _IDENTITY_QUATERNION, _QUATERNION_CONJUGATE_SIGN, _UNIT_Y, _UNIT_Z, _MAX_GUIDANCE_STEP
    if device == "auto":
        _DEFAULT_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        _DEFAULT_DEVICE = torch.device(device)
    if isinstance(dtype, torch.dtype):
        _DEFAULT_DTYPE = dtype
    else:
        _DEFAULT_DTYPE = getattr(torch, str(dtype))
    TETRAHEDRAL_WHEEL_AXES, TORQUE_ALLOCATION_MATRIX = _wheel_geometry()
    (
        _IDENTITY_QUATERNION,
        _QUATERNION_CONJUGATE_SIGN,
        _UNIT_Y,
        _UNIT_Z,
        _MAX_GUIDANCE_STEP,
    ) = _runtime_constants()


def default_device() -> torch.device:
    return _DEFAULT_DEVICE


def default_dtype() -> torch.dtype:
    return _DEFAULT_DTYPE


def as_tensor(value, *, dtype: torch.dtype | None = None, device: torch.device | str | None = None) -> torch.Tensor:
    """Convert values to tensors without detaching existing tensor graphs."""
    target_dtype = _DEFAULT_DTYPE if dtype is None else dtype
    target_device = _DEFAULT_DEVICE if device is None else torch.device(device)
    if torch.is_tensor(value):
        if value.dtype == target_dtype and value.device == target_device:
            return value
        return value.to(dtype=target_dtype, device=target_device)
    return torch.as_tensor(value, dtype=target_dtype, device=target_device)


def zeros(shape, *, dtype: torch.dtype | None = None, device: torch.device | str | None = None) -> torch.Tensor:
    return torch.zeros(shape, dtype=_DEFAULT_DTYPE if dtype is None else dtype, device=_DEFAULT_DEVICE if device is None else device)


def ones(shape, *, dtype: torch.dtype | None = None, device: torch.device | str | None = None) -> torch.Tensor:
    return torch.ones(shape, dtype=_DEFAULT_DTYPE if dtype is None else dtype, device=_DEFAULT_DEVICE if device is None else device)


def identity_quaternion() -> torch.Tensor:
    return _IDENTITY_QUATERNION


def to_numpy(value, dtype=float) -> np.ndarray:
    """Detach tensors at rendering/logging/external-library boundaries."""
    if torch.is_tensor(value):
        detached = value.detach()
        if detached.device.type != "cpu":
            detached = detached.cpu()
        return detached.numpy().astype(dtype, copy=False)
    return np.asarray(value, dtype=dtype)


def to_float(value) -> float:
    if torch.is_tensor(value):
        scalar = value if value.numel() == 1 else value.reshape(-1)[0]
        return float(scalar.item())
    return float(value)


def to_bool(value) -> bool:
    if torch.is_tensor(value):
        scalar = value if value.numel() == 1 else value.reshape(-1)[0]
        return bool(scalar.item())
    return bool(value)


def _wheel_geometry() -> tuple[torch.Tensor, torch.Tensor]:
    axes = as_tensor(
        [
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
        ]
    )
    axes = axes / torch.linalg.norm(axes, dim=1, keepdim=True)
    return axes, torch.linalg.pinv(axes.T)


TETRAHEDRAL_WHEEL_AXES, TORQUE_ALLOCATION_MATRIX = _wheel_geometry()
(
    _IDENTITY_QUATERNION,
    _QUATERNION_CONJUGATE_SIGN,
    _UNIT_Y,
    _UNIT_Z,
    _MAX_GUIDANCE_STEP,
) = _runtime_constants()


def normalize(v, eps: float = 1e-12) -> torch.Tensor:
    """Return a unit vector with zero fallback.

    Parameters
    ----------
    v : np.ndarray
        Vector to normalize.
    eps : float, optional
        Minimum norm treated as nonzero.

    Returns
    -------
    np.ndarray
        Normalized vector, or zeros with the input shape when the norm is small.
    """
    v = as_tensor(v)
    n = torch.linalg.norm(v)
    if v.device.type == "cpu":
        return v / n if n.item() > eps else torch.zeros_like(v)
    return torch.where(n > eps, v / torch.clamp(n, min=eps), torch.zeros_like(v))


def normalize_quaternion_wxyz(q_wxyz, eps: float = 1e-12) -> torch.Tensor:
    """Return a unit scalar-first quaternion.

    Parameters
    ----------
    q_wxyz : np.ndarray
        Quaternion in ``[w, x, y, z]`` order.
    eps : float, optional
        Minimum norm treated as nonzero.

    Returns
    -------
    np.ndarray
        Unit quaternion in ``[w, x, y, z]`` order, or identity for invalid input.
    """
    q = as_tensor(q_wxyz).reshape(4)
    n = torch.linalg.norm(q)
    finite = torch.all(torch.isfinite(q))
    if q.device.type == "cpu":
        return q / n if bool(finite) and n.item() > eps else _IDENTITY_QUATERNION
    normalized = q / torch.clamp(n, min=eps)
    return torch.where((finite & (n > eps)).expand_as(q), normalized, identity_quaternion())


def quat_conjugate_wxyz(q_wxyz) -> torch.Tensor:
    """Return the conjugate of a scalar-first quaternion.

    Parameters
    ----------
    q_wxyz : np.ndarray
        Quaternion in ``[w, x, y, z]`` order.

    Returns
    -------
    np.ndarray
        Quaternion conjugate in scalar-first order.
    """
    q = as_tensor(q_wxyz).reshape(4)
    return q * _QUATERNION_CONJUGATE_SIGN


def quat_multiply_wxyz(a_wxyz, b_wxyz) -> torch.Tensor:
    """Multiply two scalar-first quaternions.

    Parameters
    ----------
    a_wxyz : np.ndarray
        Left-hand quaternion in ``[w, x, y, z]`` order.
    b_wxyz : np.ndarray
        Right-hand quaternion in ``[w, x, y, z]`` order.

    Returns
    -------
    np.ndarray
        Hamilton product ``a_wxyz * b_wxyz`` in scalar-first order.
    """
    a = as_tensor(a_wxyz).reshape(4)
    b = as_tensor(b_wxyz).reshape(4)
    return torch.stack(
        (
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        )
    )


def error_quaternion_wxyz(q_bi_wxyz, q_cmd_bi_wxyz) -> torch.Tensor:
    """Compute the commanded-to-current attitude error quaternion.

    Parameters
    ----------
    q_bi_wxyz : np.ndarray
        Current body-to-inertial quaternion in ``[w, x, y, z]`` order.
    q_cmd_bi_wxyz : np.ndarray
        Commanded body-to-inertial quaternion in ``[w, x, y, z]`` order.

    Returns
    -------
    np.ndarray
        Error quaternion ``q_cmd^-1 * q`` in scalar-first order.
    """
    q_bi_wxyz = normalize_quaternion_wxyz(q_bi_wxyz)
    q_cmd_bi_wxyz = normalize_quaternion_wxyz(q_cmd_bi_wxyz)
    q_cmd_inv = quat_conjugate_wxyz(q_cmd_bi_wxyz)
    return normalize_quaternion_wxyz(quat_multiply_wxyz(q_cmd_inv, q_bi_wxyz))


def quat_from_rotvec(rotvec, eps: float = 1e-12) -> torch.Tensor:
    rotvec = as_tensor(rotvec).reshape(3)
    theta = torch.linalg.norm(rotvec)
    half = 0.5 * theta
    theta_safe = torch.clamp(theta, min=eps)
    scale = torch.where(theta > eps, torch.sin(half) / theta_safe, 0.5 - theta * theta / 48.0)
    return normalize_quaternion_wxyz(torch.cat((torch.cos(half).reshape(1), scale * rotvec)))


def quat_to_rotvec(q_wxyz, eps: float = 1e-12) -> torch.Tensor:
    q = normalize_quaternion_wxyz(q_wxyz)
    vec = q[1:4]
    vec_norm = torch.linalg.norm(vec)
    angle = 2.0 * torch.atan2(vec_norm, torch.clamp(q[0], min=eps))
    return torch.where(vec_norm > eps, vec * (angle / torch.clamp(vec_norm, min=eps)), 2.0 * vec)


def quat_apply_wxyz(q_wxyz, vector) -> torch.Tensor:
    q = normalize_quaternion_wxyz(q_wxyz)
    v = as_tensor(vector).reshape(3)
    q_vec = q[1:4]
    t = 2.0 * torch.linalg.cross(q_vec, v)
    return v + q[0] * t + torch.linalg.cross(q_vec, t)


def quat_from_matrix_wxyz(matrix, eps: float = 1e-12) -> torch.Tensor:
    """Convert a 3x3 body-to-inertial matrix to a scalar-first quaternion."""
    m = as_tensor(matrix).reshape(3, 3)
    qw = 0.5 * torch.sqrt(torch.clamp(1.0 + m[0, 0] + m[1, 1] + m[2, 2], min=eps))
    qx = 0.5 * torch.sign(m[2, 1] - m[1, 2]) * torch.sqrt(torch.clamp(1.0 + m[0, 0] - m[1, 1] - m[2, 2], min=eps))
    qy = 0.5 * torch.sign(m[0, 2] - m[2, 0]) * torch.sqrt(torch.clamp(1.0 - m[0, 0] + m[1, 1] - m[2, 2], min=eps))
    qz = 0.5 * torch.sign(m[1, 0] - m[0, 1]) * torch.sqrt(torch.clamp(1.0 - m[0, 0] - m[1, 1] + m[2, 2], min=eps))
    return normalize_quaternion_wxyz(torch.stack((qw, qx, qy, qz)))


def center_pointing_quaternion_wxyz(
    position_sc_i_m,
    velocity_sc_i_mps=None,
    prev_q_cmd_bi_wxyz=None,
) -> torch.Tensor:
    """Compute a center-pointing body-to-inertial quaternion.

    Parameters
    ----------
    position_sc_i_m : np.ndarray
        Spacecraft position relative to asteroid center in inertial coordinates [m].
    velocity_sc_i_mps : np.ndarray, optional
        Spacecraft velocity used to choose the roll reference [m/s].
    prev_q_cmd_bi_wxyz : np.ndarray, optional
        Previous command quaternion used for sign and roll continuity.

    Returns
    -------
    np.ndarray
        Body-to-inertial command quaternion in ``[w, x, y, z]`` order.
    """
    position_sc_i_m = as_tensor(position_sc_i_m).reshape(3)
    x_b_i = normalize(-position_sc_i_m)
    if to_float(torch.linalg.norm(x_b_i)) < 1e-9:
        return identity_quaternion()

    y_ref_i = None
    if prev_q_cmd_bi_wxyz is not None:
        prev_y_i = quat_apply_wxyz(prev_q_cmd_bi_wxyz, _UNIT_Y)
        y_ref_i = prev_y_i - torch.dot(prev_y_i, x_b_i) * x_b_i

    if (y_ref_i is None or to_float(torch.linalg.norm(y_ref_i)) < 1e-9) and velocity_sc_i_mps is not None:
        h_orbit_i = torch.linalg.cross(position_sc_i_m, as_tensor(velocity_sc_i_mps).reshape(3))
        if to_float(torch.linalg.norm(h_orbit_i)) > 1e-9:
            y_ref_i = torch.linalg.cross(h_orbit_i, x_b_i)

    if y_ref_i is None or to_float(torch.linalg.norm(y_ref_i)) < 1e-9:
        y_ref_i = torch.linalg.cross(_UNIT_Z, x_b_i)
        if to_float(torch.linalg.norm(y_ref_i)) < 1e-9:
            y_ref_i = torch.linalg.cross(_UNIT_Y, x_b_i)

    y_b_i = normalize(y_ref_i)
    z_b_i = normalize(torch.linalg.cross(x_b_i, y_b_i))
    y_b_i = normalize(torch.linalg.cross(z_b_i, x_b_i))

    q_cmd = quat_from_matrix_wxyz(torch.stack((x_b_i, y_b_i, z_b_i), dim=1))
    if prev_q_cmd_bi_wxyz is not None and to_float(torch.dot(q_cmd, as_tensor(prev_q_cmd_bi_wxyz).reshape(4))) < 0.0:
        q_cmd = -q_cmd
    if prev_q_cmd_bi_wxyz is not None:
        prev_q = normalize_quaternion_wxyz(prev_q_cmd_bi_wxyz)
        delta = quat_multiply_wxyz(q_cmd, quat_conjugate_wxyz(prev_q))
        rotvec = quat_to_rotvec(delta)
        angle = torch.linalg.norm(rotvec)
        if to_float(angle) > to_float(_MAX_GUIDANCE_STEP):
            limited_delta = quat_from_rotvec(
                rotvec * (_MAX_GUIDANCE_STEP / torch.clamp(angle, min=1e-12))
            )
            q_cmd = normalize_quaternion_wxyz(quat_multiply_wxyz(limited_delta, prev_q))
    return q_cmd
