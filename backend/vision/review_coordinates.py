"""Offline bounded review views and transport of axial-only human labels."""
from __future__ import annotations

import cv2
import numpy as np

from .rectified_roi import wall_line_quad


def source_channel_length_ratios(intervals, source_to_view: np.ndarray, view_shape: tuple[int, int]) -> list[float]:
    """Measure axial lengths against local wall width before raster rounding."""
    lengths,spans=_source_channel_lengths(intervals,source_to_view,view_shape)
    return (lengths/spans).tolist()


def _source_channel_lengths(intervals, source_to_view: np.ndarray, view_shape: tuple[int,int]):
    matrix = np.asarray(source_to_view, dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12
            or len(view_shape) != 2 or min(view_shape) < 2):
        raise ValueError('Finite invertible channel transform and view shape required')
    if not intervals:
        return np.empty(0),np.empty(0)
    pairs = np.asarray(intervals, dtype=float)
    height, width = view_shape
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all()
            or np.any(pairs[:, 0] < 0) or np.any(pairs[:, 1] > width-1) or np.any(pairs[:, 0] >= pairs[:, 1])):
        raise ValueError('Ordered axial intervals inside the source-bound channel required')
    center = pairs.mean(axis=1)
    points = np.stack([np.column_stack([pairs[:, 0], np.full(len(pairs), (height-1)/2)]),
                       np.column_stack([pairs[:, 1], np.full(len(pairs), (height-1)/2)]),
                       np.column_stack([center, np.zeros(len(pairs))]),
                       np.column_stack([center, np.full(len(pairs), height-1)])], axis=1)
    source = cv2.perspectiveTransform(points.reshape(-1, 1, 2), np.linalg.inv(matrix)).reshape(-1, 4, 2)
    lengths = np.linalg.norm(source[:, 1]-source[:, 0], axis=1)
    spans = np.linalg.norm(source[:, 3]-source[:, 2], axis=1)
    if not np.isfinite(source).all() or np.any(spans <= 0):
        raise ValueError('Channel projection produced invalid source lengths')
    return lengths,spans


def source_channel_measurements(
    intervals, source_to_view: np.ndarray, view_shape: tuple[int,int], *,
    known_width_um: float, depth_um: float | None = None,
    endpoint_bound_px: float | None = None, wall_bound_px: float | None = None,
    width_bound_um: float = 0., volume_correction: float = 1.,
) -> list[dict]:
    """Use known inner-wall width and preserve supplied geometric error bounds.

    Bounds are absolute source-pixel localization bounds for each endpoint and
    each wall. They describe a caller-supplied error budget, not a confidence
    interval learned from model scores. Depth is optional for axial lengths.
    """
    if (isinstance(known_width_um,bool) or not np.isfinite(known_width_um) or known_width_um<=0
            or not np.isfinite(width_bound_um) or not 0<=width_bound_um<known_width_um
            or not np.isfinite(volume_correction) or volume_correction<=0
            or depth_um is not None and (not np.isfinite(depth_um) or depth_um<=0)):
        raise ValueError('Finite positive known channel dimensions and bounded width uncertainty required')
    if (endpoint_bound_px is None)!=(wall_bound_px is None):
        raise ValueError('Endpoint and wall localization bounds must be supplied together')
    bounded=endpoint_bound_px is not None
    if bounded and (not np.isfinite([endpoint_bound_px,wall_bound_px]).all()
            or endpoint_bound_px<0 or wall_bound_px<0):
        raise ValueError('Finite nonnegative source-pixel localization bounds required')
    lengths,spans=_source_channel_lengths(intervals,source_to_view,view_shape)
    if bounded and np.any(spans<=2*wall_bound_px):
        raise ValueError('Wall localization bounds leave no positive channel span')
    from .plug_geometry import equivalent_sphere_diameter_px

    rows=[]
    for length,span in zip(lengths,spans):
        ratio=float(length/span)
        bounds=None
        if bounded:
            lower=max(0.,length-2*endpoint_bound_px)/(span+2*wall_bound_px)
            upper=(length+2*endpoint_bound_px)/(span-2*wall_bound_px)
            bounds=[float(lower*(known_width_um-width_bound_um)),float(upper*(known_width_um+width_bound_um))]
        rows.append(dict(length_width_ratio=ratio,source_length_px=float(length),source_wall_span_px=float(span),
            known_channel_width_um=known_width_um,axial_length_um=ratio*known_width_um,
            axial_length_bounds_um=bounds,
            equivalent_sphere_diameter_um=(float(equivalent_sphere_diameter_px(
                ratio*known_width_um,depth_um,known_width_um,volume_correction)) if depth_um is not None else None),
            depth_um=depth_um,volume_correction=volume_correction,
            localization_bounds_source='caller-supplied absolute source-pixel bounds' if bounded else None))
    return rows

def bounded_channel_view(
    raw: np.ndarray, walls: list[dict], *, inset_px: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return an interior observation band, source transform and source quad.

    An inset is a sampling exclusion, never a replacement physical wall or a
    calibration. Wall validity still requires independent review. Image x stays
    left-to-right regardless of fluid direction; exterior pixels are not added.
    """
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError('finite grayscale original required')
    if not np.isfinite(inset_px) or inset_px < 0:
        raise ValueError('finite nonnegative inset required')
    lines = []
    for wall in walls:
        line = dict(wall)
        if not np.isfinite([line[k] for k in ('x1', 'y1', 'x2', 'y2')]).all():
            raise ValueError('finite wall coordinates required')
        if line['x1'] > line['x2']:
            line = dict(x1=line['x2'], y1=line['y2'], x2=line['x1'], y2=line['y1'])
        lines.append(line)
    geometry = wall_line_quad(raw.shape[1], raw.shape[0], lines)
    if geometry is None:
        raise ValueError('valid registered geometry required')
    quad, width, _ = geometry
    if not cv2.isContourConvex(quad):
        raise ValueError('crossing or degenerate walls')
    top, bottom = quad[:2].copy(), quad[[3, 2]].copy()
    delta = bottom-top
    separation = np.linalg.norm(delta, axis=1)
    if np.any(separation <= 2*inset_px+2):
        raise ValueError('inset leaves insufficient interior')
    top += inset_px*delta/separation[:, None]
    bottom -= inset_px*delta/separation[:, None]
    quad = np.array([top[0], top[1], bottom[1], bottom[0]], np.float32)
    # Refuse extrapolated imagery, including a constant/repeated border that
    # could otherwise become an apparent endcap.
    if (np.any(quad[:, 0] < 0) or np.any(quad[:, 0] > raw.shape[1]-1)
            or np.any(quad[:, 1] < 0) or np.any(quad[:, 1] > raw.shape[0]-1)):
        raise ValueError('observation band leaves original sensor')
    height = max(2, round(float(np.mean(separation))-2*inset_px))
    target = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], np.float32)
    transform = cv2.getPerspectiveTransform(quad, target)
    view = cv2.warpPerspective(raw, transform, (width, height), flags=cv2.INTER_LINEAR)
    return view, transform, quad


def transport_axial_interval(
    interval: list[float], source_to_old: np.ndarray,
    source_to_new: np.ndarray, new_shape: tuple[int, int], *, flow_sign: int,
) -> dict:
    """Project two axial lines, retaining the transverse-position uncertainty.

    Endpoint-only review never recorded y. Each old endpoint therefore denotes
    a line. Intersect that line with the top, middle and bottom of the new view;
    do not invent an exact sensor point for the annotation.
    """
    a = np.asarray(interval, float)
    if a.shape != (2,) or not np.isfinite(a).all() or a[0] >= a[1]:
        raise ValueError('ordered finite endpoints required')
    if type(flow_sign) is not int or flow_sign not in (-1, 1):
        raise ValueError('explicit flow_sign -1 or +1 required')
    if len(new_shape) != 2 or min(new_shape) < 2:
        raise ValueError('two-dimensional nonempty view required')
    matrices = [np.asarray(m, float) for m in (source_to_old, source_to_new)]
    if any(m.shape != (3, 3) or not np.isfinite(m).all()
           or abs(np.linalg.det(m)) < 1e-12 for m in matrices):
        raise ValueError('invertible finite transforms required')
    relation = matrices[0] @ np.linalg.inv(matrices[1])
    ys = np.array([0., (new_shape[0]-1)/2, new_shape[0]-1])
    projected = []
    for endpoint in a:
        denominator = relation[0, 0]-endpoint*relation[2, 0]
        if abs(denominator) < 1e-10:
            raise ValueError('endpoint line cannot be represented axially')
        x = (endpoint*(relation[2, 1]*ys+relation[2, 2])
             -relation[0, 1]*ys-relation[0, 2])/denominator
        projected.append(x)
    values = np.asarray(projected)
    if not np.isfinite(values).all() or np.any(values[0] >= values[1]):
        raise ValueError('transport reversed or invalid endpoints')
    centre = values[:, 1].tolist()
    return dict(
        interval_at_midline_px=centre,
        endpoint_x_ranges_px=[[float(v.min()), float(v.max())] for v in values],
        length_range_px=[float(v) for v in [np.min(values[1]-values[0]), np.max(values[1]-values[0])]],
        leading_endpoint_at_midline_px=centre[0 if flow_sign < 0 else 1],
        trailing_endpoint_at_midline_px=centre[1 if flow_sign < 0 else 0],
        fully_inside_view=bool(np.all(values >= 0) and np.all(values <= new_shape[1]-1)),
        transverse_position_recorded=False,
        physical_scale_qualified=False,
    )
