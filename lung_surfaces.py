#!/usr/bin/env python3
"""Quadric lung-surface fitting and divergence-theorem volume displacement.

Each lung in each CT scan is fit with a height-map quadric surface
    h = a*u^2 + b*v^2 + c*u*v + d*u + e*v + f
where (u, v) are the two plan axes and h is the height axis. The surface's
boundary loop is the convex hull of the lung's (u, v) footprint, arclength
resampled to a fixed point count and rotated so point i of the FRC loop is
the angular analogue of point i of the TLC loop. Connecting analogue points
with side-wall triangles closes the two caps into one solid, whose signed
volume comes from the divergence theorem.

Mesh orientation and signed-volume conventions are adapted from
Dog_Dynamics/services/fiber_geometry.py so both projects' volumes agree in
methodology: positive volume means the target (TLC) surface lies, on net, above
the reference (FRC) surface along the height axis.
"""
from __future__ import annotations

import numpy as np
import cv2


# ----------------------------------------------------------------------
# Axis bookkeeping
# ----------------------------------------------------------------------
def plan_axes_for(height_axis: int) -> list[int]:
    return [a for a in range(3) if a != height_axis]


def split_axes(points: np.ndarray, height_axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Split (N, 3) points into (N, 2) plan coordinates and (N,) heights."""
    pts = np.asarray(points, dtype=float)
    plan = plan_axes_for(height_axis)
    return pts[:, plan], pts[:, height_axis]


def merge_axes(plan_xy: np.ndarray, heights: np.ndarray, height_axis: int) -> np.ndarray:
    """Recombine plan coordinates and heights into (N, 3) points."""
    plan_xy = np.asarray(plan_xy, dtype=float)
    out = np.zeros((len(plan_xy), 3), dtype=float)
    plan = plan_axes_for(height_axis)
    out[:, plan[0]] = plan_xy[:, 0]
    out[:, plan[1]] = plan_xy[:, 1]
    out[:, height_axis] = heights
    return out


# ----------------------------------------------------------------------
# Quadric surface fit
# ----------------------------------------------------------------------
def _design_matrix(plan_xy: np.ndarray) -> np.ndarray:
    u, v = plan_xy[:, 0], plan_xy[:, 1]
    return np.column_stack([u * u, v * v, u * v, u, v, np.ones_like(u)])


def fit_quadric(points: np.ndarray, height_axis: int = 2) -> tuple[np.ndarray, float]:
    """Least-squares height-map quadric. Returns (coefficients, RMS residual)."""
    plan_xy, heights = split_axes(points, height_axis)
    if len(plan_xy) < 6:
        raise ValueError(f"Need at least 6 points to fit a quadric surface, got {len(plan_xy)}")
    A = _design_matrix(plan_xy)
    coeffs, *_ = np.linalg.lstsq(A, heights, rcond=None)
    rms = float(np.sqrt(np.mean((A @ coeffs - heights) ** 2)))
    return coeffs, rms


def quadric_height(coeffs: np.ndarray, plan_xy: np.ndarray) -> np.ndarray:
    return _design_matrix(np.asarray(plan_xy, dtype=float)) @ coeffs


# ----------------------------------------------------------------------
# Footprint boundary loop
# ----------------------------------------------------------------------
def _shoelace_area(loop_xy: np.ndarray) -> float:
    x, y = loop_xy[:, 0], loop_xy[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def resample_closed_loop(loop_xy: np.ndarray, n_samples: int) -> np.ndarray:
    """Arclength-uniform resampling of a closed 2D polygon (no repeated endpoint)."""
    pts = np.asarray(loop_xy, dtype=float)
    closed = np.vstack([pts, pts[:1]])
    diffs = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    total = cum[-1]
    if total == 0:
        raise ValueError("Boundary loop has zero length")
    targets = np.linspace(0.0, total, n_samples, endpoint=False)
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(diffs) - 1)
    span = cum[idx + 1] - cum[idx]
    alpha = np.where(span == 0, 0.0, (targets - cum[idx]) / np.where(span == 0, 1.0, span))
    return (1.0 - alpha)[:, None] * closed[idx] + alpha[:, None] * closed[idx + 1]


def footprint_boundary(points_xy: np.ndarray, n_samples: int = 96) -> np.ndarray:
    """Convex-hull boundary of a plan footprint, resampled counterclockwise and
    rolled so point 0 sits at angle 0 from the centroid. The angular alignment
    is what lets point i on one scan's loop map to point i on the other's."""
    pts = np.asarray(points_xy, dtype=np.float32)
    if len(pts) < 3:
        raise ValueError(f"Need at least 3 points for a footprint boundary, got {len(pts)}")
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(float)
    if hull.shape[0] < 3:
        raise ValueError("Footprint is degenerate (collinear points)")
    if _shoelace_area(hull) < 0:
        hull = hull[::-1]
    loop = resample_closed_loop(hull, n_samples)
    centroid = loop.mean(axis=0)
    angles = np.arctan2(loop[:, 1] - centroid[1], loop[:, 0] - centroid[0])
    start = int(np.argmin(np.abs(angles)))
    return np.roll(loop, -start, axis=0)


# ----------------------------------------------------------------------
# Mesh construction
# ----------------------------------------------------------------------
def cap_triangles(loop_xy: np.ndarray, coeffs: np.ndarray, height_axis: int, n_rings: int = 8) -> np.ndarray:
    """Triangulated quadric cap over a convex footprint: concentric rings of the
    boundary loop shrunk toward the centroid, laddered together, with a fan at
    the center. The outermost ring is the boundary loop itself so cap and side
    walls share vertices exactly."""
    loop_xy = np.asarray(loop_xy, dtype=float)
    n = len(loop_xy)
    centroid = loop_xy.mean(axis=0)

    rings = []
    for k in range(1, n_rings + 1):
        ring_xy = centroid + (k / n_rings) * (loop_xy - centroid)
        rings.append(merge_axes(ring_xy, quadric_height(coeffs, ring_xy), height_axis))
    center = merge_axes(centroid[None, :], quadric_height(coeffs, centroid[None, :]), height_axis)[0]

    triangles = []
    first = rings[0]
    for i in range(n):
        j = (i + 1) % n
        triangles.append([center, first[i], first[j]])
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n):
            j = (i + 1) % n
            triangles.append([r0[i], r1[i], r1[j]])
            triangles.append([r0[i], r1[j], r0[j]])
    return np.asarray(triangles, dtype=float)


def wall_triangles(loop0: np.ndarray, loop1: np.ndarray) -> np.ndarray:
    """Side walls connecting boundary point i of loop0 to its analogue on loop1."""
    if loop0.shape != loop1.shape:
        raise ValueError(f"Boundary loops must have matching shapes; got {loop0.shape} and {loop1.shape}")
    n = len(loop0)
    sides = []
    for i in range(n):
        j = (i + 1) % n
        sides.append([loop0[i], loop0[j], loop1[i]])
        sides.append([loop0[j], loop1[j], loop1[i]])
    return np.asarray(sides, dtype=float)


# ----------------------------------------------------------------------
# Orientation & signed volume (ported from Dog_Dynamics fiber_geometry.py)
# ----------------------------------------------------------------------
def loop_mean_normal(loop: np.ndarray) -> np.ndarray:
    """Unit normal of a closed loop from its vector area."""
    pts = np.asarray(loop, dtype=float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    normal = np.zeros(3)
    for i in range(len(pts) - 1):
        normal += np.cross(pts[i], pts[i + 1])
    norm = np.linalg.norm(normal)
    return normal / norm if norm else normal


def mesh_vector_area(triangles: np.ndarray) -> np.ndarray:
    return 0.5 * np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).sum(axis=0)


def oriented_like(triangles: np.ndarray, reference_direction: np.ndarray) -> np.ndarray:
    """Flip the whole mesh if its net normal points against reference_direction."""
    if float(np.dot(mesh_vector_area(triangles), reference_direction)) < 0:
        return triangles[:, [0, 2, 1], :]
    return triangles


def signed_volume_from_triangles(triangles: np.ndarray) -> float:
    """Divergence-theorem signed volume of a closed, consistently oriented mesh."""
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def signed_displacement_volume(triangles: np.ndarray, height_axis: int) -> float:
    """Net signed volume of a closed reference-to-target solid: positive where
    the target lies above the reference along the height axis, minus where it
    lies below. The sign comes from the whole mesh, so it stays correct when the
    two surfaces cross. Loops run counterclockwise in plan coordinates; for
    height axis Y the plan axes (X, Z) are an odd permutation, which mirrors
    the mesh and flips its raw sign."""
    handedness = -1.0 if height_axis == 1 else 1.0
    return handedness * signed_volume_from_triangles(triangles)


# ----------------------------------------------------------------------
# Full enclosed solid between one lung's FRC and TLC surfaces
# ----------------------------------------------------------------------
def build_enclosed_solid(
    points_ref: np.ndarray,
    points_target: np.ndarray,
    height_axis: int = 2,
    n_boundary: int = 96,
    n_rings: int = 8,
) -> dict:
    """Fit quadric surfaces to a lung's reference (FRC) and target (TLC) point
    clouds, close them into one solid via analogue boundary connections, and
    compute the divergence-theorem signed volume between them."""
    coeffs0, rms0 = fit_quadric(points_ref, height_axis)
    coeffs1, rms1 = fit_quadric(points_target, height_axis)

    plan0, _ = split_axes(points_ref, height_axis)
    plan1, _ = split_axes(points_target, height_axis)
    loop0_xy = footprint_boundary(plan0, n_boundary)
    loop1_xy = footprint_boundary(plan1, n_boundary)

    loop0 = merge_axes(loop0_xy, quadric_height(coeffs0, loop0_xy), height_axis)
    loop1 = merge_axes(loop1_xy, quadric_height(coeffs1, loop1_xy), height_axis)

    cap0 = cap_triangles(loop0_xy, coeffs0, height_axis, n_rings)
    cap1 = cap_triangles(loop1_xy, coeffs1, height_axis, n_rings)

    # Caps face away from each other so the closed surface points outward:
    # reference cap against its loop normal, target cap with it.
    cap0 = oriented_like(cap0, -loop_mean_normal(loop0))
    cap1 = oriented_like(cap1, loop_mean_normal(loop1))
    walls = wall_triangles(loop0, loop1)

    all_triangles = np.vstack([cap0, cap1, walls])
    volume = signed_displacement_volume(all_triangles, height_axis)

    return {
        "volume": volume,
        "cap0": cap0,
        "cap1": cap1,
        "walls": walls,
        "loop0": loop0,
        "loop1": loop1,
        "coeffs0": coeffs0,
        "coeffs1": coeffs1,
        "rms0": rms0,
        "rms1": rms1,
        "n_points0": len(points_ref),
        "n_points1": len(points_target),
    }


# ----------------------------------------------------------------------
# Ribcage: radial (cylindrical) version of the same solid
# ----------------------------------------------------------------------
# The ribcage wraps around the body, so it is not a height map over any plane.
# It is unrolled about the body axis into (arc, axial, radius) coordinates,
# where radius plays the role of height, fit there with the same quadric, then
# rolled back into XYZ before the volume is measured.
def body_axis_center(points: np.ndarray, body_axis: int = 2) -> np.ndarray:
    """Plan-view midpoint of a whole ribcage (both sides). Percentiles keep a
    few stray points from shifting it."""
    plan_xy, _ = split_axes(points, body_axis)
    low, high = np.percentile(plan_xy, [1, 99], axis=0)
    return (low + high) / 2.0


def unroll(
    points: np.ndarray, center: np.ndarray, body_axis: int, angle0: float, arc_scale: float
) -> np.ndarray:
    """XYZ -> (arc, axial, radius). Angles are measured from angle0, and
    arc_scale converts them to length units comparable with the axial axis."""
    plan_xy, axial = split_axes(points, body_axis)
    d = plan_xy - center
    angle = np.arctan2(d[:, 1], d[:, 0]) - angle0
    angle = (angle + np.pi) % (2.0 * np.pi) - np.pi
    return np.column_stack([angle * arc_scale, axial, np.hypot(d[:, 0], d[:, 1])])


def roll_up(
    flat: np.ndarray, center: np.ndarray, body_axis: int, angle0: float, arc_scale: float
) -> np.ndarray:
    """Inverse of unroll; accepts any (..., 3) array."""
    flat = np.asarray(flat, dtype=float)
    pts = flat.reshape(-1, 3)
    angle = pts[:, 0] / arc_scale + angle0
    plan_xy = center + pts[:, 2:3] * np.column_stack([np.cos(angle), np.sin(angle)])
    return merge_axes(plan_xy, pts[:, 1], body_axis).reshape(flat.shape)


def build_radial_solid(
    points_ref: np.ndarray,
    points_target: np.ndarray,
    center: np.ndarray,
    body_axis: int = 2,
    n_boundary: int = 96,
    n_rings: int = 24,
) -> dict:
    """Ribcage counterpart of build_enclosed_solid for one side of the chest.
    Both scans share the same center, so positive volume means the target (TLC)
    wall lies outside the reference (FRC) wall."""
    plan_xy, _ = split_axes(points_ref, body_axis)
    d = plan_xy - center
    mean_direction = d.mean(axis=0)
    angle0 = float(np.arctan2(mean_direction[1], mean_direction[0]))
    arc_scale = float(np.hypot(d[:, 0], d[:, 1]).mean())
    frame = (center, body_axis, angle0, arc_scale)

    solid = build_enclosed_solid(
        unroll(points_ref, *frame), unroll(points_target, *frame), 2, n_boundary, n_rings
    )
    if min(solid["cap0"][..., 2].min(), solid["cap1"][..., 2].min()) <= 0:
        raise ValueError(
            "The fitted ribcage surface passes through the body axis. Check the body axis setting, "
            "the left/right assignment, and that interior points were removed."
        )

    for name in ("cap0", "cap1", "walls", "loop0", "loop1"):
        solid[name] = roll_up(solid[name], *frame)

    # Radius plays the role of height, so positive means outward displacement.
    triangles = np.vstack([solid["cap0"], solid["cap1"], solid["walls"]])
    solid["volume"] = signed_displacement_volume(triangles, body_axis)
    return solid


# ----------------------------------------------------------------------
# 3D visualization of the enclosed solids
# ----------------------------------------------------------------------
REFERENCE_SURFACE_COLOR = "#d9a441"   # FRC cap
TARGET_SURFACE_COLOR = "#4f8fd8"      # TLC cap
SIDE_WALL_COLOR = "#b7c0cc"           # analogue-connection walls


def _set_axes_equal(ax) -> None:
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    center = limits.mean(axis=1)
    radius = 0.5 * np.max(limits[:, 1] - limits[:, 0])
    ax.set_xlim3d(center[0] - radius, center[0] + radius)
    ax.set_ylim3d(center[1] - radius, center[1] + radius)
    ax.set_zlim3d(center[2] - radius, center[2] + radius)


def plot_enclosed_solids(
    solids: dict[str, dict],
    *,
    title: str = "Enclosed Lung Surfaces (FRC to TLC)",
    reference_label: str = "FRC surface",
    target_label: str = "TLC surface",
    show: bool = True,
    save_path: str | None = None,
):
    """Plot one or more enclosed solids (e.g. {"Left lung": solid, "Right lung": solid})
    in a single interactive 3D figure."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    all_triangles = []
    face_colors = []
    for solid in solids.values():
        for tris, color, alpha in (
            (solid["cap0"], REFERENCE_SURFACE_COLOR, 0.9),
            (solid["cap1"], TARGET_SURFACE_COLOR, 0.9),
            (solid["walls"], SIDE_WALL_COLOR, 0.4),
        ):
            all_triangles.append(tris)
            face_colors.extend([to_rgba(color, alpha)] * len(tris))
    all_triangles = np.vstack(all_triangles)
    ax.add_collection3d(Poly3DCollection(all_triangles, facecolors=face_colors, linewidth=0))

    for solid in solids.values():
        loop0 = np.vstack([solid["loop0"], solid["loop0"][:1]])
        loop1 = np.vstack([solid["loop1"], solid["loop1"][:1]])
        ax.plot(loop0[:, 0], loop0[:, 1], loop0[:, 2], color="#8a5a00", linewidth=1.8)
        ax.plot(loop1[:, 0], loop1[:, 1], loop1[:, 2], color="#1f4f7a", linewidth=1.8)

    legend_handles = [
        Patch(facecolor=REFERENCE_SURFACE_COLOR, edgecolor="#8a5a00", label=reference_label),
        Patch(facecolor=TARGET_SURFACE_COLOR, edgecolor="#1f4f7a", label=target_label),
        Patch(facecolor=SIDE_WALL_COLOR, edgecolor="#5a6572", label="Side walls (analogue connections)"),
    ]

    pts = all_triangles.reshape(-1, 3)
    ax.auto_scale_xyz(pts[:, 0], pts[:, 1], pts[:, 2])
    _set_axes_equal(ax)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.legend(handles=legend_handles, loc="upper right")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
