#!/usr/bin/env python3
from __future__ import annotations

import csv
import glob
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygon, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lung_surfaces import (
    body_axis_center,
    build_enclosed_solid,
    build_radial_solid,
    plan_axes_for,
    plot_enclosed_solids,
    split_axes,
)

# ----------------------------------------------------------------------
# 0. Segmentation Targets
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class SegmentationTarget:
    """What the user chose to isolate, and the wording/geometry that goes with it."""

    name: str
    blurb: str                 # target selection card
    menu_blurb: str
    fit_blurb: str
    keep_hint: str             # step 1 instructions
    side_noun: str             # "Left <side_noun>"
    axis_label: str
    sign_note: str             # {axis} is filled in with the axis name
    results_filename: str
    radial: bool               # True: radius fit about the body axis; False: height map
    can_delete_inside: bool    # offer "delete inside curves" while filtering


DIAPHRAGM = SegmentationTarget(
    name="Diaphragm",
    blurb="Isolate the hemidiaphragms (the domed surface under each lung).",
    menu_blurb="Clean both CT scans, then fit quadric lung surfaces and compute FRC-to-TLC volume displacement.",
    fit_blurb=(
        "Fit four quadric lung surfaces (left/right at FRC and TLC), enclose each lung's pair, "
        "and compute volume displacement via the divergence theorem."
    ),
    keep_hint="Draw curves around hemidiaphragms. External voxels will be deleted.",
    side_noun="lung",
    axis_label="Height axis (dome direction):",
    sign_note="Positive = TLC surface lies above the FRC surface along the {axis} axis; negative = below.",
    results_filename="volume_displacement.csv",
    radial=False,
    can_delete_inside=False,
)

RIBCAGE = SegmentationTarget(
    name="Ribcage",
    blurb="Isolate the ribcage (the chest wall that wraps around the lungs).",
    menu_blurb="Clean both CT scans, then fit radial ribcage surfaces and compute FRC-to-TLC volume displacement.",
    fit_blurb=(
        "Fit four quadric ribcage surfaces (left/right at FRC and TLC) as radius from the body axis, "
        "enclose each side's pair, and compute volume displacement via the divergence theorem."
    ),
    keep_hint=(
        "Draw curves around the ribcage to keep it, or switch to 'Delete inside curves' "
        "to remove points from the middle of the chest."
    ),
    side_noun="ribcage",
    axis_label="Body axis (head-foot direction):",
    sign_note="Positive = the TLC chest wall lies outside the FRC wall (expansion away from the {axis} axis); negative = inside.",
    results_filename="ribcage_volume_displacement.csv",
    radial=True,
    can_delete_inside=True,
)

TARGETS = (DIAPHRAGM, RIBCAGE)


# ----------------------------------------------------------------------
# 1. Aero Theme Setup
# ----------------------------------------------------------------------
LIGHT_PALETTE = {
    "SKY_TOP": "#eef7fd",
    "SKY_BOTTOM": "#d9eaf7",
    "CARD_BG": "#ffffff",
    "CARD_BORDER": "#c6dcec",
    "TEXT_DARK": "#000000",
    "TEXT_MUTED": "#333333",
    "ACCENT": "#1e9be2",
    "ACCENT_DARK": "#1478b8",
    "ACCENT_LIGHT": "#45b4f1",
    "ACCENT_SOFT": "#e2f2fc",
    "BORDER_SOFT": "#b7d3e6",
    "BTN_GRAD_TOP": "#ffffff",
    "BTN_GRAD_MID": "#f2f9fe",
    "BTN_GRAD_BOTTOM": "#e4f1fa",
    "BTN_DISABLED_BG": "#f2f5f8",
    "BTN_DISABLED_BORDER": "#dbe4ec",
    "DISABLED_TEXT": "#9aa8b5",
    "PRIMARY_DISABLED_BG": "#cde1ef",
    "PRIMARY_DISABLED_BORDER": "#a5c8de",
    "PRIMARY_DISABLED_TEXT": "#6b8296",
    "SLIDER_GROOVE": "#cfe3f1",
}


def _checkmark_icon_path() -> str:
    out = Path(tempfile.gettempdir()) / "boriek_checkmark.png"
    pm = QPixmap(24, 24)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor("#ffffff"))
    pen.setWidthF(24 * 0.16)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPolyline(QPolygonF([QPointF(5.28, 12.48), QPointF(10.08, 17.28), QPointF(18.72, 6.72)]))
    p.end()
    pm.save(str(out), "PNG")
    return out.as_posix()


def build_qss(p: dict) -> str:
    return f"""
QMainWindow, QDialog {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p['SKY_TOP']}, stop:1 {p['SKY_BOTTOM']}); }}
QWidget {{ color: {p['TEXT_DARK']}; font-family: "Segoe UI", sans-serif; font-size: 13px; }}
QLabel {{ background: transparent; }}
QFrame#StepCard {{ background: {p['CARD_BG']}; border: 1px solid {p['CARD_BORDER']}; border-radius: 10px; }}
QGroupBox {{ background: {p['CARD_BG']}; border: 1px solid {p['CARD_BORDER']}; border-radius: 8px; margin-top: 12px; padding-top: 10px; font-weight: bold; }}
QLabel#Header {{ font-size: 18px; font-weight: bold; color: {p['TEXT_DARK']}; }}
QLabel#SubHeader {{ color: {p['TEXT_MUTED']}; font-size: 12px; }}
QPushButton {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p['BTN_GRAD_TOP']}, stop:0.5 {p['BTN_GRAD_MID']}, stop:1 {p['BTN_GRAD_BOTTOM']}); border: 1px solid {p['BORDER_SOFT']}; border-radius: 7px; padding: 6px 14px; font-weight: bold; }}
QPushButton:hover {{ background: {p['ACCENT_SOFT']}; border-color: {p['ACCENT']}; }}
QPushButton:disabled {{ background: {p['BTN_DISABLED_BG']}; border-color: {p['BTN_DISABLED_BORDER']}; color: {p['DISABLED_TEXT']}; }}
QPushButton#Primary {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p['ACCENT_LIGHT']}, stop:0.5 {p['ACCENT']}, stop:1 {p['ACCENT_DARK']}); border: 1px solid {p['ACCENT_DARK']}; color: white; }}
QPushButton#Primary:disabled {{ background: {p['PRIMARY_DISABLED_BG']}; border-color: {p['PRIMARY_DISABLED_BORDER']}; color: {p['PRIMARY_DISABLED_TEXT']}; }}
QSlider::groove:horizontal {{ height: 6px; background: {p['SLIDER_GROOVE']}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {p['ACCENT']}; border-radius: 3px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; background: white; border: 1px solid {p['ACCENT_DARK']}; }}
"""


def apply_aero_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    check_path = _checkmark_icon_path()
    app.setStyleSheet(build_qss(LIGHT_PALETTE).replace("{CHECK_ICON}", check_path))


# ----------------------------------------------------------------------
# 2. CSV Parser & Physical Coordinates Calibration
# ----------------------------------------------------------------------
def read_points_csv(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a CSV of X, Y, Z[, Intensity] rows (header rows skipped automatically)."""
    coords, intensities = [], []

    with open(filepath, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            try:
                vals = [float(c.strip()) for c in row if c.strip()]
                if len(vals) >= 3:
                    coords.append(vals[:3])
                    intensities.append(vals[3] if len(vals) >= 4 else 1.0)
            except ValueError:
                continue

    coords = np.array(coords, dtype=np.float32)
    intensities = np.array(intensities, dtype=np.float32)

    if len(coords) == 0:
        raise ValueError(f"No numeric coordinates found in {filepath}")

    return coords, intensities


def load_csv_as_volume(
    filepath: str | None = None,
    target_shape: tuple[int, int, int] = (120, 240, 240),
    margin_percent: float = 0.20,
) -> tuple[np.ndarray, str, dict]:
    if filepath is None:
        csv_files = glob.glob("*.csv")
        if not csv_files:
            raise FileNotFoundError("No CSV file found in current directory.")
        filepath = csv_files[0]

    coords, intensities = read_points_csv(filepath)

    z_dim, y_dim, x_dim = target_shape
    min_c = coords.min(axis=0)
    max_c = coords.max(axis=0)
    span = np.maximum(max_c - min_c, 1e-5)

    min_c_padded = min_c - (span * margin_percent)
    max_c_padded = max_c + (span * margin_percent)
    ranges_padded = max_c_padded - min_c_padded

    norm = (coords - min_c_padded) / ranges_padded
    x_idx = np.clip((norm[:, 0] * (x_dim - 1)).astype(int), 0, x_dim - 1)
    y_idx = np.clip((norm[:, 1] * (y_dim - 1)).astype(int), 0, y_dim - 1)
    z_idx = np.clip((norm[:, 2] * (z_dim - 1)).astype(int), 0, z_dim - 1)

    volume = np.zeros(target_shape, dtype=np.float32)
    np.add.at(volume, (z_idx, y_idx, x_idx), intensities)

    if volume.max() > 0:
        volume = (volume / volume.max() * 255.0).astype(np.uint8)
    else:
        volume = volume.astype(np.uint8)

    metadata = {
        "min_c_padded": min_c_padded,
        "ranges_padded": ranges_padded,
        "shape": target_shape,
    }

    return volume, filepath, metadata


def volume_to_physical_points(volume: np.ndarray, metadata: dict) -> np.ndarray:
    """Physical (X, Y, Z) coordinates of every non-zero voxel."""
    nz = np.argwhere(volume > 0)
    if len(nz) == 0:
        return np.empty((0, 3), dtype=float)

    z_dim, y_dim, x_dim = metadata["shape"]
    min_c = metadata["min_c_padded"]
    ranges = metadata["ranges_padded"]

    z_idx, y_idx, x_idx = nz[:, 0], nz[:, 1], nz[:, 2]
    phys_x = min_c[0] + (x_idx / max(1, x_dim - 1)) * ranges[0]
    phys_y = min_c[1] + (y_idx / max(1, y_dim - 1)) * ranges[1]
    phys_z = min_c[2] + (z_idx / max(1, z_dim - 1)) * ranges[2]

    return np.column_stack([phys_x, phys_y, phys_z]).astype(float)


def export_volume_to_csv(volume: np.ndarray, metadata: dict, output_filepath: str) -> int:
    nz = np.argwhere(volume > 0)
    if len(nz) == 0:
        return 0

    points = volume_to_physical_points(volume, metadata)
    intensities = volume[nz[:, 0], nz[:, 1], nz[:, 2]]
    rows = np.column_stack([points, intensities])

    with open(output_filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["X", "Y", "Z", "Intensity"])
        writer.writerows(rows)

    return len(rows)


# ----------------------------------------------------------------------
# 3. Interactive 3D Visualizer Window
# ----------------------------------------------------------------------
class Segmentation3DWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Real-Time 3D Segmentation & Extrusion Viewer")
        self.resize(650, 650)

        self.volume: np.ndarray | None = None
        
        # Fixed screen-space initial matrix
        self.rot_mat = np.eye(3, dtype=np.float32)

        self.zoom = 1.8
        self.last_mouse_pos = QPoint()
        self.is_dragging = False

        self.active_polygons: list[list[tuple[int, int]]] = []
        self.active_step: str = ""

        # Slice plane display settings
        self.show_slice_plane = False
        self.active_slice_plane = "coronal"
        self.active_slice_idx = 0

        self.setMouseTracking(True)

    def set_volume(self, volume: np.ndarray):
        self.volume = volume
        self.update()

    def set_active_extrusion(self, polygons: list[list[tuple[int, int]]], view_step: str):
        self.active_polygons = polygons
        self.active_step = view_step
        self.update()

    def set_slice_plane_info(self, visible: bool, orientation: str = "coronal", slice_idx: int = 0):
        self.show_slice_plane = visible
        self.active_slice_plane = orientation.lower()
        self.active_slice_idx = slice_idx
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = True
            self.last_mouse_pos = event.position().toPoint()

    def mouseMoveEvent(self, event):
        if self.is_dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = event.position().toPoint() - self.last_mouse_pos
            self.last_mouse_pos = event.position().toPoint()

            # Mouse horizontal drag (dx) -> Rotation around FIXED Vertical Screen Axis (Y-Screen)
            # Mouse vertical drag (dy)   -> Rotation around FIXED Horizontal Screen Axis (X-Screen)
            dx = delta.x() * 0.005
            dy = delta.y() * 0.005

            c_y, s_y = np.cos(dx), np.sin(dx)
            rot_y = np.array([[c_y, 0, s_y],
                              [0,   1, 0  ],
                              [-s_y, 0, c_y]], dtype=np.float32)

            c_x, s_x = np.cos(dy), np.sin(dy)
            rot_x = np.array([[1, 0,   0  ],
                              [0, c_x, -s_x],
                              [0, s_x,  c_x]], dtype=np.float32)

            # Pre-multiplying (rot_x @ rot_y @ self.rot_mat) applies rotations 
            # relative to the FIXED SCREEN AXES, regardless of point cloud orientation
            self.rot_mat = rot_x @ rot_y @ self.rot_mat
            
            # Orthonormalize to eliminate matrix scaling drift
            u, _, vh = np.linalg.svd(self.rot_mat)
            self.rot_mat = u @ vh
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_dragging = False

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        self.zoom *= 1.1 if delta > 0 else (1.0 / 1.1)
        self.zoom = float(np.clip(self.zoom, 0.3, 5.0))
        self.update()

    def _transform_points(self, coords: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shifted = coords.astype(np.float32) - center
        rot = shifted @ self.rot_mat.T

        cx, cy_sc = self.width() / 2.0, self.height() / 2.0
        scale = min(self.width(), self.height()) / max(center * 2.0) * self.zoom

        proj_x = cx + rot[:, 0] * scale
        proj_y = cy_sc - rot[:, 1] * scale
        depths = rot[:, 2]

        return proj_x, proj_y, depths

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#121921"))

        if self.volume is None:
            return

        z_dim, y_dim, x_dim = self.volume.shape
        center = np.array([z_dim / 2.0, y_dim / 2.0, x_dim / 2.0], dtype=np.float32)

        # 1. Point Cloud Rendering
        nz = np.argwhere(self.volume > 0)
        if len(nz) > 0:
            if len(nz) > 15000:
                nz = nz[:: (len(nz) // 15000)]

            proj_x, proj_y, depths = self._transform_points(nz, center)
            order = np.argsort(depths)

            proj_x, proj_y = proj_x[order], proj_y[order]
            norm_depth = cv2.normalize(depths[order], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            colormap = cv2.applyColorMap(norm_depth, cv2.COLORMAP_VIRIDIS)

            for i in range(len(proj_x)):
                px, py = proj_x[i], proj_y[i]
                if 0 <= px < self.width() and 0 <= py < self.height():
                    b, g, r = colormap[i, 0]
                    painter.setPen(QColor(int(r), int(g), int(b)))
                    painter.drawPoint(int(px), int(py))

        # 2. Extruded Wireframe
        if self.active_polygons and self.active_step in ["axial", "coronal", "sagittal"]:
            pen_wire = QPen(QColor("#00ffff"), 1, Qt.PenStyle.DashLine)
            painter.setPen(pen_wire)

            for poly in self.active_polygons:
                if len(poly) < 2:
                    continue

                pts = np.array(poly)
                top_cap, bot_cap = [], []

                for ix, iy in pts:
                    if self.active_step == "axial":
                        top_cap.append([0, iy, ix])
                        bot_cap.append([z_dim - 1, iy, ix])
                    elif self.active_step == "coronal":
                        top_cap.append([iy, 0, ix])
                        bot_cap.append([iy, y_dim - 1, ix])
                    elif self.active_step == "sagittal":
                        top_cap.append([iy, ix, 0])
                        bot_cap.append([iy, ix, x_dim - 1])

                top_cap = np.array(top_cap)
                bot_cap = np.array(bot_cap)

                tx, ty, _ = self._transform_points(top_cap, center)
                bx, by, _ = self._transform_points(bot_cap, center)

                qtop = QPolygon([QPoint(int(x), int(y)) for x, y in zip(tx, ty)])
                qbot = QPolygon([QPoint(int(x), int(y)) for x, y in zip(bx, by)])

                painter.drawPolyline(qtop)
                painter.drawPolyline(qbot)

                stride = max(1, len(top_cap) // 12)
                for i in range(0, len(top_cap), stride):
                    painter.drawLine(int(tx[i]), int(ty[i]), int(bx[i]), int(by[i]))

        # 3. Active Voxel Slice Plane Quad Rendering
        if self.show_slice_plane:
            s = self.active_slice_idx
            if self.active_slice_plane == "coronal":
                s_clamped = np.clip(s, 0, y_dim - 1)
                plane_pts = np.array([
                    [0, s_clamped, 0],
                    [z_dim - 1, s_clamped, 0],
                    [z_dim - 1, s_clamped, x_dim - 1],
                    [0, s_clamped, x_dim - 1]
                ], dtype=np.float32)
            elif self.active_slice_plane == "axial":
                s_clamped = np.clip(s, 0, z_dim - 1)
                plane_pts = np.array([
                    [s_clamped, 0, 0],
                    [s_clamped, y_dim - 1, 0],
                    [s_clamped, y_dim - 1, x_dim - 1],
                    [s_clamped, 0, x_dim - 1]
                ], dtype=np.float32)
            else:  # sagittal
                s_clamped = np.clip(s, 0, x_dim - 1)
                plane_pts = np.array([
                    [0, 0, s_clamped],
                    [z_dim - 1, 0, s_clamped],
                    [z_dim - 1, y_dim - 1, s_clamped],
                    [0, y_dim - 1, s_clamped]
                ], dtype=np.float32)

            px, py, _ = self._transform_points(plane_pts, center)
            poly_plane = QPolygon([QPoint(int(x), int(y)) for x, y in zip(px, py)])

            painter.setPen(QPen(QColor("#ffd700"), 2, Qt.PenStyle.SolidLine))
            painter.setBrush(QColor(255, 215, 0, 50))
            painter.drawPolygon(poly_plane)

        painter.setPen(QColor("#a9c9de"))
        painter.drawText(15, 25, "Fixed Screen Rotation | Drag L/R: Yaw | Drag U/D: Pitch | Wheel: Zoom")


# ----------------------------------------------------------------------
# 4. Orthogonal Masking Operations
# ----------------------------------------------------------------------
def create_2d_mask(shape_2d: tuple[int, int], polygons: list[list[tuple[int, int]]]) -> np.ndarray:
    mask = np.zeros(shape_2d, dtype=np.uint8)
    for poly in polygons:
        if len(poly) > 2:
            pts = np.array(poly, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def apply_orthogonal_mask(
    volume: np.ndarray,
    view_type: str,
    polygons: list[list[tuple[int, int]]],
    delete_inside: bool = False,
) -> np.ndarray:
    """Zero every voxel outside the polygons (or inside them, if delete_inside)."""
    z_dim, y_dim, x_dim = volume.shape

    if view_type == "axial":
        mask_2d = create_2d_mask((y_dim, x_dim), polygons) ^ delete_inside
        volume[:, ~mask_2d] = 0
    elif view_type == "coronal":
        mask_2d = create_2d_mask((z_dim, x_dim), polygons) ^ delete_inside
        for y in range(y_dim):
            volume[:, y, :][~mask_2d] = 0
    elif view_type == "sagittal":
        mask_2d = create_2d_mask((z_dim, y_dim), polygons) ^ delete_inside
        for x in range(x_dim):
            volume[:, :, x][~mask_2d] = 0

    return volume


# ----------------------------------------------------------------------
# 5. Canvas Widgets
# ----------------------------------------------------------------------
class FreehandCanvas(QWidget):
    drawing_updated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.background_pixmap = None
        self.image_shape = (1, 1)
        self.polygons: list[list[QPoint]] = []
        self.current_polyline: list[QPoint] = []
        self.drawing = False
        self.setMouseTracking(True)

    def set_frame_image(self, img_array: np.ndarray):
        self.image_shape = img_array.shape
        smoothed = cv2.GaussianBlur(img_array, (3, 3), 0)
        norm = cv2.normalize(smoothed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

        h, w, ch = colored.shape
        qimg = QImage(colored.data, w, h, ch * w, QImage.Format_RGB888)
        self.background_pixmap = QPixmap.fromImage(qimg)
        self.update()

    def get_scaled_polygons(self) -> list[list[tuple[int, int]]]:
        if not self.background_pixmap:
            return []

        scaled = self.background_pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )

        off_x = (self.width() - scaled.width()) / 2.0
        off_y = (self.height() - scaled.height()) / 2.0

        scale_x = self.image_shape[1] / max(1.0, float(scaled.width()))
        scale_y = self.image_shape[0] / max(1.0, float(scaled.height()))

        all_polys = list(self.polygons)
        if self.drawing and len(self.current_polyline) > 1:
            all_polys.append(self.current_polyline)

        img_polygons = []
        for poly in all_polys:
            img_poly = []
            for pt in poly:
                ix = int(np.clip((pt.x() - off_x) * scale_x, 0, self.image_shape[1] - 1))
                iy = int(np.clip((pt.y() - off_y) * scale_y, 0, self.image_shape[0] - 1))
                img_poly.append((ix, iy))
            img_polygons.append(img_poly)
        return img_polygons

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            self.current_polyline = [event.position().toPoint()]
            self.drawing_updated.emit()
            self.update()

    def mouseMoveEvent(self, event):
        if self.drawing and (event.buttons() & Qt.MouseButton.LeftButton):
            self.current_polyline.append(event.position().toPoint())
            self.drawing_updated.emit()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.drawing:
            self.drawing = False
            if len(self.current_polyline) > 2:
                self.polygons.append(list(self.current_polyline))
            self.current_polyline = []
            self.drawing_updated.emit()
            self.update()

    def clear_curves(self):
        self.polygons.clear()
        self.current_polyline.clear()
        self.drawing_updated.emit()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.background_pixmap:
            scaled = self.background_pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

        pen_closed = QPen(QColor("#1e9be2"), 2, Qt.PenStyle.SolidLine)
        painter.setPen(pen_closed)
        painter.setBrush(QColor(30, 155, 226, 45))
        for poly in self.polygons:
            painter.drawPolygon(QPolygon(poly))

        if self.drawing and len(self.current_polyline) > 1:
            pen_active = QPen(QColor("#45b4f1"), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen_active)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygon(self.current_polyline))


class VoxelBrushCanvas(QWidget):
    volume_modified = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.volume: np.ndarray | None = None
        self.slice_idx = 0
        self.view_orientation = "coronal"
        self.mode = "add"
        self.brush_radius = 5
        self.is_painting = False
        self.mouse_pos = QPoint(-100, -100)
        self.setMouseTracking(True)

    def set_volume(self, volume: np.ndarray):
        self.volume = volume
        self.update_slice_bounds()

    def set_orientation(self, orientation: str):
        self.view_orientation = orientation.lower()
        self.update_slice_bounds()

    def update_slice_bounds(self):
        if self.volume is None:
            return
        z_dim, y_dim, x_dim = self.volume.shape
        if self.view_orientation == "coronal":
            self.slice_idx = min(self.slice_idx, y_dim - 1)
        elif self.view_orientation == "axial":
            self.slice_idx = min(self.slice_idx, z_dim - 1)
        elif self.view_orientation == "sagittal":
            self.slice_idx = min(self.slice_idx, x_dim - 1)
        self.update()

    def set_slice(self, idx: int):
        self.slice_idx = idx
        self.update()

    def apply_brush_at_pos(self, pt: QPoint):
        if self.volume is None or not self.rect().contains(pt):
            return

        scaled_w, scaled_h = self.width(), self.height()
        z_dim, y_dim, x_dim = self.volume.shape

        if self.view_orientation == "coronal":
            img_h, img_w = z_dim, x_dim
        elif self.view_orientation == "axial":
            img_h, img_w = y_dim, x_dim
        else:
            img_h, img_w = z_dim, y_dim

        aspect_img = img_w / img_h
        aspect_canvas = scaled_w / scaled_h

        if aspect_canvas > aspect_img:
            render_h = scaled_h
            render_w = int(render_h * aspect_img)
        else:
            render_w = scaled_w
            render_h = int(render_w / aspect_img)

        off_x = (scaled_w - render_w) / 2.0
        off_y = (scaled_h - render_h) / 2.0

        ix = int((pt.x() - off_x) * (img_w / max(1.0, float(render_w))))
        iy = int((pt.y() - off_y) * (img_h / max(1.0, float(render_h))))

        if 0 <= ix < img_w and 0 <= iy < img_h:
            r = self.brush_radius
            val = 255 if self.mode == "add" else 0

            if self.view_orientation == "coronal":
                cz, cy, cx = iy, self.slice_idx, ix
            elif self.view_orientation == "axial":
                cz, cy, cx = self.slice_idx, iy, ix
            else:
                cz, cy, cx = iy, ix, self.slice_idx

            z_min, z_max = max(0, cz - r), min(z_dim, cz + r + 1)
            y_min, y_max = max(0, cy - r), min(y_dim, cy + r + 1)
            x_min, x_max = max(0, cx - r), min(x_dim, cx + r + 1)

            zz, yy, xx = np.ogrid[z_min - cz : z_max - cz, y_min - cy : y_max - cy, x_min - cx : x_max - cx]
            sphere_mask = (zz**2 + yy**2 + xx**2) <= (r**2)

            self.volume[z_min:z_max, y_min:y_max, x_min:x_max][sphere_mask] = val
            self.volume_modified.emit()
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_painting = True
            self.apply_brush_at_pos(event.position().toPoint())

    def mouseMoveEvent(self, event):
        self.mouse_pos = event.position().toPoint()
        if self.is_painting:
            self.apply_brush_at_pos(self.mouse_pos)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_painting = False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.volume is not None:
            if self.view_orientation == "coronal":
                slice_data = self.volume[:, self.slice_idx, :]
            elif self.view_orientation == "axial":
                slice_data = self.volume[self.slice_idx, :, :]
            else:
                slice_data = self.volume[:, :, self.slice_idx]

            colored = cv2.applyColorMap(slice_data, cv2.COLORMAP_VIRIDIS)
            colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

            h, w, ch = colored.shape
            qimg = QImage(colored.data, w, h, ch * w, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)

            scaled = pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

        if self.rect().contains(self.mouse_pos):
            pen_color = QColor("#0f9d58") if self.mode == "add" else QColor("#d93025")
            painter.setPen(QPen(pen_color, 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(self.mouse_pos, self.brush_radius * 2, self.brush_radius * 2)


# ----------------------------------------------------------------------
# 6. Main Wizard Application
# ----------------------------------------------------------------------
class SegmentationWizard(QMainWindow):
    STEPS = ["axial", "coronal", "sagittal", "custom_edit"]

    # Emits the cleaned dataset as (N, 3) physical points when the user finishes.
    segmentation_complete = Signal(object)

    def __init__(self, volume: np.ndarray, filename: str, metadata: dict, target: SegmentationTarget = DIAPHRAGM):
        super().__init__()
        self.target = target
        self.setWindowTitle(f"BORIEK - {target.name} Filtering [{filename}]")
        self.resize(1000, 750)

        self.volume = volume
        self.filename = filename
        self.metadata = metadata
        self.current_step_idx = 0

        self.three_d_window = Segmentation3DWindow()
        self.three_d_window.set_volume(self.volume)
        self.three_d_window.show()

        self.init_ui()
        self.load_current_step()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        self.card = QFrame()
        self.card.setObjectName("StepCard")
        card_layout = QVBoxLayout(self.card)

        header_bar = QHBoxLayout()
        header_text_box = QVBoxLayout()

        self.title_label = QLabel()
        self.title_label.setObjectName("Header")
        self.status_label = QLabel()
        self.status_label.setObjectName("SubHeader")

        header_text_box.addWidget(self.title_label)
        header_text_box.addWidget(self.status_label)

        self.btn_toggle_3d = QPushButton("Pop Out 3D View")
        self.btn_toggle_3d.clicked.connect(self.toggle_3d_window)

        header_bar.addLayout(header_text_box)
        header_bar.addStretch()
        header_bar.addWidget(self.btn_toggle_3d)

        card_layout.addLayout(header_bar)

        self.stack = QStackedWidget()

        # Step 1-3 Canvas Area
        self.step123_container = QWidget()
        step123_layout = QHBoxLayout(self.step123_container)

        self.canvas = FreehandCanvas()
        self.canvas.drawing_updated.connect(self.on_canvas_drawing_updated)
        step123_layout.addWidget(self.canvas, stretch=3)

        self.nav_panel = QGroupBox("View Controls")
        nav_layout = QVBoxLayout(self.nav_panel)

        self.chk_mip = QCheckBox("Max Intensity Projection (MIP)")
        self.chk_mip.setChecked(True)
        self.chk_mip.toggled.connect(self.refresh_canvas_image)

        self.step_slice_label = QLabel("Slice Navigation:")
        self.step_slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.step_slice_slider.valueChanged.connect(self.refresh_canvas_image)

        nav_layout.addWidget(self.chk_mip)
        nav_layout.addWidget(self.step_slice_label)
        nav_layout.addWidget(self.step_slice_slider)

        # Keeping the inside is the default; a ribcage also needs hollowing out.
        self.radio_keep_inside = QRadioButton("Keep inside curves")
        self.radio_delete_inside = QRadioButton("Delete inside curves")
        self.radio_keep_inside.setChecked(True)
        for radio in (self.radio_keep_inside, self.radio_delete_inside):
            nav_layout.addWidget(radio)
            radio.setVisible(self.target.can_delete_inside)
        nav_layout.addStretch()

        step123_layout.addWidget(self.nav_panel, stretch=1)
        self.stack.addWidget(self.step123_container)

        # Step 4 Voxel Brush Area
        self.step4_container = QWidget()
        step4_layout = QHBoxLayout(self.step4_container)

        self.brush_canvas = VoxelBrushCanvas()
        self.brush_canvas.volume_modified.connect(self.on_volume_modified)
        step4_layout.addWidget(self.brush_canvas, stretch=3)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)

        brush_group = QGroupBox("Custom Voxel Editing")
        bg_layout = QVBoxLayout(brush_group)

        self.radio_add = QRadioButton("Add Voxels (+)")
        self.radio_del = QRadioButton("Delete Voxels (-)")
        self.radio_add.setChecked(True)
        self.radio_add.toggled.connect(self.on_brush_mode_change)

        lbl_radius = QLabel("3D Brush Radius (px):")
        self.radius_slider = QSlider(Qt.Orientation.Horizontal)
        self.radius_slider.setRange(2, 25)
        self.radius_slider.setValue(6)
        self.radius_slider.valueChanged.connect(self.on_radius_change)

        bg_layout.addWidget(self.radio_add)
        bg_layout.addWidget(self.radio_del)
        bg_layout.addWidget(lbl_radius)
        bg_layout.addWidget(self.radius_slider)

        slice_group = QGroupBox("Slice Navigation & 3D Visualization")
        sg_layout = QVBoxLayout(slice_group)

        lbl_plane = QLabel("Slice Plane:")
        self.combo_plane = QComboBox()
        self.combo_plane.addItems(["Coronal", "Axial", "Sagittal"])
        self.combo_plane.setCurrentText("Coronal")
        self.combo_plane.currentTextChanged.connect(self.on_plane_changed)

        self.edit_slice_label = QLabel("Slice: 0")
        self.edit_slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.edit_slice_slider.valueChanged.connect(self.on_edit_slice_changed)

        self.chk_show_slice_3d = QCheckBox("Show Slice Plane in 3D View")
        self.chk_show_slice_3d.setChecked(True)
        self.chk_show_slice_3d.toggled.connect(self.update_slice_3d_plane)

        sg_layout.addWidget(lbl_plane)
        sg_layout.addWidget(self.combo_plane)
        sg_layout.addWidget(self.edit_slice_label)
        sg_layout.addWidget(self.edit_slice_slider)
        sg_layout.addWidget(self.chk_show_slice_3d)

        panel_layout.addWidget(brush_group)
        panel_layout.addWidget(slice_group)
        panel_layout.addStretch()

        step4_layout.addWidget(panel, stretch=1)
        self.stack.addWidget(self.step4_container)

        card_layout.addWidget(self.stack, stretch=1)

        # Toolbar
        toolbar = QHBoxLayout()
        self.btn_clear = QPushButton("Clear Curves")
        self.btn_clear.clicked.connect(self.canvas.clear_curves)

        self.btn_export = QPushButton("Export CSV...")
        self.btn_export.clicked.connect(self.export_csv_dialog)

        self.btn_next = QPushButton("Apply & Proceed")
        self.btn_next.setObjectName("Primary")
        self.btn_next.clicked.connect(self.next_step)

        toolbar.addWidget(self.btn_clear)
        toolbar.addWidget(self.btn_export)
        toolbar.addStretch()
        toolbar.addWidget(self.btn_next)

        card_layout.addLayout(toolbar)
        main_layout.addWidget(self.card)

    def toggle_3d_window(self):
        if self.three_d_window.isVisible():
            self.three_d_window.hide()
        else:
            self.three_d_window.show()

    def on_canvas_drawing_updated(self):
        step = self.STEPS[self.current_step_idx]
        polys = self.canvas.get_scaled_polygons()
        self.three_d_window.set_active_extrusion(polys, step)
        self.update_action_buttons()

    def on_volume_modified(self):
        self.three_d_window.update()

    def on_brush_mode_change(self):
        self.brush_canvas.mode = "add" if self.radio_add.isChecked() else "delete"

    def on_radius_change(self, val):
        self.brush_canvas.brush_radius = val

    def on_plane_changed(self, plane_name: str):
        self.brush_canvas.set_orientation(plane_name)
        z_dim, y_dim, x_dim = self.volume.shape

        if plane_name.lower() == "coronal":
            max_s = y_dim - 1
        elif plane_name.lower() == "axial":
            max_s = z_dim - 1
        else:
            max_s = x_dim - 1

        self.edit_slice_slider.setRange(0, max_s)
        self.edit_slice_slider.setValue(max_s // 2)
        self.update_slice_3d_plane()

    def on_edit_slice_changed(self, val):
        self.edit_slice_label.setText(f"Slice: {val} / {self.edit_slice_slider.maximum()}")
        self.brush_canvas.set_slice(val)
        self.update_slice_3d_plane()

    def update_slice_3d_plane(self):
        if self.STEPS[self.current_step_idx] == "custom_edit":
            visible = self.chk_show_slice_3d.isChecked()
            plane = self.combo_plane.currentText()
            idx = self.edit_slice_slider.value()
            self.three_d_window.set_slice_plane_info(visible, plane, idx)

    def refresh_canvas_image(self):
        step = self.STEPS[self.current_step_idx]
        is_mip = self.chk_mip.isChecked()
        s_idx = self.step_slice_slider.value()

        if step == "axial":
            img = np.max(self.volume, axis=0) if is_mip else self.volume[s_idx, :, :]
        elif step == "coronal":
            img = np.max(self.volume, axis=1) if is_mip else self.volume[:, s_idx, :]
        elif step == "sagittal":
            img = np.max(self.volume, axis=2) if is_mip else self.volume[:, :, s_idx]
        else:
            return

        self.canvas.set_frame_image(img)

    def load_current_step(self):
        step = self.STEPS[self.current_step_idx]

        if step in ["axial", "coronal", "sagittal"]:
            self.stack.setCurrentWidget(self.step123_container)
            self.btn_clear.setVisible(True)
            self.btn_next.setText("Apply & Proceed")
            self.three_d_window.set_slice_plane_info(False)

            z_dim, y_dim, x_dim = self.volume.shape
            if step == "axial":
                self.title_label.setText("Step 1: Axial Projection Filtering")
                self.status_label.setText(self.target.keep_hint)
                max_slice = z_dim - 1
            elif step == "coronal":
                self.title_label.setText("Step 2: Coronal Projection Filtering")
                self.status_label.setText("Draw curves enclosing surviving points on the Coronal view.")
                max_slice = y_dim - 1
            elif step == "sagittal":
                self.title_label.setText("Step 3: Sagittal Projection Filtering")
                self.status_label.setText("Draw curves enclosing surviving points on the Sagittal view.")
                max_slice = x_dim - 1

            self.step_slice_slider.blockSignals(True)
            self.step_slice_slider.setRange(0, max_slice)
            self.step_slice_slider.setValue(max_slice // 2)
            self.step_slice_slider.blockSignals(False)

            self.radio_keep_inside.setChecked(True)
            self.canvas.clear_curves()
            self.refresh_canvas_image()

        elif step == "custom_edit":
            self.stack.setCurrentWidget(self.step4_container)
            self.title_label.setText("Step 4: Interactive Manual Voxel Editor")
            self.status_label.setText("Use 2D view to add (+) or delete (-) voxels. Live updates reflect in 3D window.")
            self.btn_clear.setVisible(False)
            self.btn_next.setText("Finish & Save Mask")

            self.three_d_window.set_active_extrusion([], "")
            self.brush_canvas.set_volume(self.volume)
            self.combo_plane.setCurrentText("Coronal")
            self.on_plane_changed("Coronal")

        self.update_action_buttons()

    def update_action_buttons(self):
        step = self.STEPS[self.current_step_idx]
        if step in ["axial", "coronal", "sagittal"]:
            self.btn_next.setEnabled(len(self.canvas.polygons) > 0)
        else:
            self.btn_next.setEnabled(True)

    def next_step(self):
        step = self.STEPS[self.current_step_idx]

        if step in ["axial", "coronal", "sagittal"]:
            scaled_polys = self.canvas.get_scaled_polygons()
            self.volume = apply_orthogonal_mask(
                self.volume, step, scaled_polys, delete_inside=self.radio_delete_inside.isChecked()
            )
            self.three_d_window.set_active_extrusion([], "")
            self.three_d_window.update()

        if self.current_step_idx < len(self.STEPS) - 1:
            self.current_step_idx += 1
            self.load_current_step()
        else:
            self.finish_wizard()

    def finish_wizard(self):
        reply = QMessageBox.question(
            self,
            "Save Cleaned CSV",
            "Save the cleaned dataset to a CSV file before finishing?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.export_csv_dialog()

        points = volume_to_physical_points(self.volume, self.metadata)
        self.segmentation_complete.emit(points)
        self.three_d_window.close()
        self.close()

    def export_csv_dialog(self):
        default_out = str(Path(self.filename).stem) + "_segmented.csv"
        out_path, _ = QFileDialog.getSaveFileName(self, "Export Segmented Dataset to New CSV", default_out, "CSV Files (*.csv)")

        if out_path:
            count = export_volume_to_csv(self.volume, self.metadata, out_path)
            QMessageBox.information(self, "Export Complete", f"Successfully saved {count} non-zero 3D points to:\n{out_path}")

    def closeEvent(self, event):
        self.three_d_window.close()
        super().closeEvent(event)


# ----------------------------------------------------------------------
# 7. Surface Fitting & Volume Displacement Wizard
# ----------------------------------------------------------------------
AXIS_NAMES = ("X", "Y", "Z")


class AnalysisWizard(QMainWindow):
    """Assign left/right points per scan, fit four quadric surfaces, and
    compute FRC-to-TLC volume displacement via the divergence theorem."""

    SCAN_STEPS = ("FRC", "TLC")

    def __init__(self, scan_points: dict[str, np.ndarray], target: SegmentationTarget = DIAPHRAGM):
        super().__init__()
        self.target = target
        self.setWindowTitle(f"BORIEK - {target.name} Surface Fitting & Volume Displacement")
        self.resize(1000, 750)

        self.scan_points = scan_points
        self.height_axis = 2
        self.assignments: dict[str, dict[str, np.ndarray]] = {}
        self.solids: dict[str, dict] | None = None
        self.current_step_idx = 0  # 0 = FRC lasso, 1 = TLC lasso, 2 = results
        self._topdown: dict | None = None

        self.init_ui()
        self.load_current_step()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        self.card = QFrame()
        self.card.setObjectName("StepCard")
        card_layout = QVBoxLayout(self.card)

        self.title_label = QLabel()
        self.title_label.setObjectName("Header")
        self.status_label = QLabel()
        self.status_label.setObjectName("SubHeader")
        self.status_label.setWordWrap(True)
        card_layout.addWidget(self.title_label)
        card_layout.addWidget(self.status_label)

        self.stack = QStackedWidget()

        # Lasso page (shared by the FRC and TLC steps)
        self.lasso_container = QWidget()
        lasso_layout = QHBoxLayout(self.lasso_container)

        self.canvas = FreehandCanvas()
        self.canvas.drawing_updated.connect(self.on_lasso_updated)
        lasso_layout.addWidget(self.canvas, stretch=3)

        panel = QGroupBox("Left / Right Assignment")
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(QLabel(self.target.axis_label))
        self.axis_combo = QComboBox()
        self.axis_combo.addItems(list(AXIS_NAMES))
        self.axis_combo.setCurrentText("Z")
        self.axis_combo.currentTextChanged.connect(self.on_axis_changed)
        panel_layout.addWidget(self.axis_combo)

        self.counts_label = QLabel()
        self.counts_label.setWordWrap(True)
        panel_layout.addWidget(self.counts_label)
        panel_layout.addStretch()
        lasso_layout.addWidget(panel, stretch=1)
        self.stack.addWidget(self.lasso_container)

        # Results page
        self.results_container = QWidget()
        results_layout = QVBoxLayout(self.results_container)
        self.results_label = QLabel()
        self.results_label.setTextFormat(Qt.TextFormat.RichText)
        self.results_label.setWordWrap(True)
        results_layout.addWidget(self.results_label)

        results_buttons = QHBoxLayout()
        self.btn_plot = QPushButton("Show 3D Surfaces...")
        self.btn_plot.clicked.connect(self.show_surfaces)
        self.btn_export_results = QPushButton("Export Results CSV...")
        self.btn_export_results.clicked.connect(self.export_results)
        results_buttons.addWidget(self.btn_plot)
        results_buttons.addWidget(self.btn_export_results)
        results_buttons.addStretch()
        results_layout.addLayout(results_buttons)
        results_layout.addStretch()
        self.stack.addWidget(self.results_container)

        card_layout.addWidget(self.stack, stretch=1)

        toolbar = QHBoxLayout()
        self.btn_clear = QPushButton("Clear Curves")
        self.btn_clear.clicked.connect(self.canvas.clear_curves)
        self.btn_next = QPushButton("Apply & Proceed")
        self.btn_next.setObjectName("Primary")
        self.btn_next.clicked.connect(self.next_step)
        toolbar.addWidget(self.btn_clear)
        toolbar.addStretch()
        toolbar.addWidget(self.btn_next)
        card_layout.addLayout(toolbar)

        main_layout.addWidget(self.card)

    # ── top-down view & lasso handling ────────────────────────────────
    def _build_topdown(self):
        key = self.SCAN_STEPS[self.current_step_idx]
        pts = self.scan_points[key]
        plan, _ = split_axes(pts, self.height_axis)
        u, v = plan[:, 0], plan[:, 1]

        u_min, v_min = float(u.min()), float(v.min())
        u_range = max(float(u.max()) - u_min, 1e-5)
        v_range = max(float(v.max()) - v_min, 1e-5)

        w = 520
        h = int(np.clip(round(w * v_range / u_range), 160, 900))
        u_idx = np.clip(((u - u_min) / u_range * (w - 1)).astype(int), 0, w - 1)
        v_idx = np.clip(((v - v_min) / v_range * (h - 1)).astype(int), 0, h - 1)

        img = np.zeros((h, w), dtype=np.float32)
        np.add.at(img, (v_idx, u_idx), 1.0)
        # Square-root compresses dynamic range so sparse regions stay visible.
        img = cv2.normalize(np.sqrt(img), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        self._topdown = {"key": key, "points": pts, "u_idx": u_idx, "v_idx": v_idx, "shape": (h, w)}
        self.canvas.clear_curves()
        self.canvas.set_frame_image(img)

    def _left_mask(self) -> np.ndarray | None:
        if self._topdown is None:
            return None
        polys = self.canvas.get_scaled_polygons()
        if not any(len(p) > 2 for p in polys):
            return None
        mask_2d = create_2d_mask(self._topdown["shape"], polys)
        return mask_2d[self._topdown["v_idx"], self._topdown["u_idx"]]

    def on_lasso_updated(self):
        mask = self._left_mask()
        noun = self.target.side_noun
        if mask is None:
            self.counts_label.setText(
                f"Draw a loop around the LEFT {noun}'s points. Everything outside the loop becomes the RIGHT {noun}."
            )
            self.btn_next.setEnabled(False)
            return
        n_left = int(mask.sum())
        n_right = int(len(mask) - n_left)
        self.counts_label.setText(f"LEFT {noun} (circled): {n_left:,} points\nRIGHT {noun} (rest): {n_right:,} points")
        self.btn_next.setEnabled(n_left >= 6 and n_right >= 6)

    def on_axis_changed(self, name: str):
        self.height_axis = AXIS_NAMES.index(name)
        if self.current_step_idx == 0:
            self.load_current_step()

    def apply_lasso(self) -> bool:
        mask = self._left_mask()
        if mask is None:
            QMessageBox.warning(self, "No Selection", f"Draw a closed loop around the LEFT {self.target.side_noun}'s points first.")
            return False
        n_left = int(mask.sum())
        n_right = int(len(mask) - n_left)
        if n_left < 6 or n_right < 6:
            QMessageBox.warning(
                self,
                "Not Enough Points",
                f"Each side needs at least 6 points to fit a quadric surface (LEFT: {n_left}, RIGHT: {n_right}).",
            )
            return False
        pts = self._topdown["points"]
        self.assignments[self._topdown["key"]] = {"Left": pts[mask], "Right": pts[~mask]}
        return True

    # ── step flow ─────────────────────────────────────────────────────
    def load_current_step(self):
        if self.current_step_idx < len(self.SCAN_STEPS):
            key = self.SCAN_STEPS[self.current_step_idx]
            scan_num = self.current_step_idx + 1
            plan = plan_axes_for(self.height_axis)

            self.stack.setCurrentWidget(self.lasso_container)
            self.title_label.setText(f"Step {scan_num}: Assign Left / Right - Scan {scan_num} ({key})")
            self.status_label.setText(
                f"Top-down view (horizontal = {AXIS_NAMES[plan[0]]}, vertical = {AXIS_NAMES[plan[1]]}). "
                f"Circle the LEFT {self.target.side_noun}'s points; everything else becomes the RIGHT {self.target.side_noun}."
            )
            # The height axis must match across scans, so it locks after step 1.
            self.axis_combo.setEnabled(self.current_step_idx == 0)
            self.btn_clear.setVisible(True)
            self.btn_next.setText("Apply & Proceed")
            self._build_topdown()
            self.on_lasso_updated()
        else:
            self.stack.setCurrentWidget(self.results_container)
            self.title_label.setText("Step 3: Quadric Surfaces & Volume Displacement")
            self.status_label.setText(
                f"Four quadric surfaces fitted (left/right {self.target.side_noun} at FRC and TLC); each side's pair is "
                "enclosed by connecting boundary analogues, and volume comes from the divergence theorem."
            )
            self.btn_clear.setVisible(False)
            self.btn_next.setText("Done")
            self.btn_next.setEnabled(True)
            self.run_analysis()

    def next_step(self):
        if self.current_step_idx < len(self.SCAN_STEPS):
            if not self.apply_lasso():
                return
            self.current_step_idx += 1
            self.load_current_step()
        else:
            self.close()

    # ── analysis & results ────────────────────────────────────────────
    def build_solids(self) -> dict[str, dict]:
        frc, tlc = self.assignments["FRC"], self.assignments["TLC"]
        sides = ("Left", "Right")
        if self.target.radial:
            # One center for both sides and both scans, so radii are comparable.
            center = body_axis_center(self.scan_points["FRC"], self.height_axis)
            return {s: build_radial_solid(frc[s], tlc[s], center, body_axis=self.height_axis) for s in sides}
        return {s: build_enclosed_solid(frc[s], tlc[s], height_axis=self.height_axis) for s in sides}

    def run_analysis(self):
        try:
            solids = self.build_solids()
        except Exception as e:
            QMessageBox.critical(self, "Analysis Failed", str(e))
            self.current_step_idx = 0
            self.load_current_step()
            return

        self.solids = solids
        total = sum(s["volume"] for s in solids.values())
        axis_name = AXIS_NAMES[self.height_axis]

        rows = ""
        for side, s in solids.items():
            rows += (
                f"<tr><td>{side} {self.target.side_noun}</td><td align='right'>{s['n_points0']:,}</td>"
                f"<td align='right'>{s['n_points1']:,}</td>"
                f"<td align='right'>{s['rms0']:.3f}</td><td align='right'>{s['rms1']:.3f}</td>"
                f"<td align='right'><b>{s['volume']:,.2f}</b></td></tr>"
            )
        self.results_label.setText(
            f"<h3>{self.target.name} volume displacement (divergence theorem)</h3>"
            "<table cellpadding='6'>"
            "<tr><th>Side</th><th>FRC pts</th><th>TLC pts</th>"
            "<th>FRC fit RMS</th><th>TLC fit RMS</th><th>Signed volume</th></tr>"
            f"{rows}"
            f"<tr><td colspan='5'><b>Total</b></td><td align='right'><b>{total:,.2f}</b></td></tr>"
            "</table>"
            f"<p>Units: CSV coordinate units cubed. {self.target.sign_note.format(axis=axis_name)}</p>"
        )

    def show_surfaces(self):
        if self.solids:
            plot_enclosed_solids(
                {f"{side} {self.target.side_noun}": solid for side, solid in self.solids.items()},
                title=f"Enclosed {self.target.name} Surfaces (FRC to TLC)",
            )

    def export_results(self):
        if not self.solids:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Volume Displacement Results", self.target.results_filename, "CSV Files (*.csv)"
        )
        if not out_path:
            return

        axis_name = AXIS_NAMES[self.height_axis]
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Side" if self.target.radial else "Lung",
                 "FRC_points", "TLC_points", "FRC_fit_RMS", "TLC_fit_RMS",
                 "signed_volume", "abs_volume",
                 "body_axis" if self.target.radial else "height_axis"]
            )
            total = 0.0
            for side, s in self.solids.items():
                writer.writerow(
                    [side, s["n_points0"], s["n_points1"], f"{s['rms0']:.6g}", f"{s['rms1']:.6g}",
                     f"{s['volume']:.9g}", f"{abs(s['volume']):.9g}", axis_name]
                )
                total += s["volume"]
            writer.writerow(["Total", "", "", "", "", f"{total:.9g}", f"{abs(total):.9g}", axis_name])
        QMessageBox.information(self, "Export Complete", f"Saved volume displacement results to:\n{out_path}")


# ----------------------------------------------------------------------
# 8. Main Menu
# ----------------------------------------------------------------------
class MainMenuWindow(QMainWindow):
    """Home menu: clean both CT scans, then fit surfaces and compute displacement."""

    SCAN_INFO = {
        "FRC": ("1. Scan 1 - FRC", "First CT scan (functional residual capacity)."),
        "TLC": ("2. Scan 2 - TLC", "Second CT scan (total lung capacity)."),
    }

    change_target_requested = Signal()

    def __init__(self, target: SegmentationTarget = DIAPHRAGM):
        super().__init__()
        self.target = target
        self.setWindowTitle(f"BORIEK - {target.name} Volume Displacement")
        self.resize(1050, 430)

        self.scan_points: dict[str, np.ndarray | None] = {"FRC": None, "TLC": None}
        self.scan_status: dict[str, QLabel] = {}
        self._windows: list[QMainWindow] = []

        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        header = QLabel(f"{self.target.name} Volume Displacement Pipeline")
        header.setObjectName("Header")
        sub = QLabel(self.target.menu_blurb)
        sub.setObjectName("SubHeader")
        btn_change = QPushButton("Change Target...")
        btn_change.clicked.connect(self.change_target_requested)

        header_text = QVBoxLayout()
        header_text.addWidget(header)
        header_text.addWidget(sub)
        header_bar = QHBoxLayout()
        header_bar.addLayout(header_text)
        header_bar.addStretch()
        header_bar.addWidget(btn_change)
        outer.addLayout(header_bar)

        cards = QHBoxLayout()
        for key in self.SCAN_INFO:
            cards.addWidget(self._scan_card(key))
        cards.addWidget(self._analysis_card())
        outer.addLayout(cards, stretch=1)

    def _scan_card(self, key: str) -> QFrame:
        title, blurb = self.SCAN_INFO[key]
        card = QFrame()
        card.setObjectName("StepCard")
        layout = QVBoxLayout(card)

        title_label = QLabel(title)
        title_label.setObjectName("Header")
        blurb_label = QLabel(blurb)
        blurb_label.setObjectName("SubHeader")
        blurb_label.setWordWrap(True)
        status = QLabel("No data loaded.")
        status.setWordWrap(True)
        self.scan_status[key] = status

        btn_clean = QPushButton("Load && Clean CSV...")
        btn_clean.clicked.connect(lambda _=False, k=key: self.clean_scan(k))
        btn_direct = QPushButton("Use Already-Cleaned CSV...")
        btn_direct.clicked.connect(lambda _=False, k=key: self.load_clean_scan(k))

        layout.addWidget(title_label)
        layout.addWidget(blurb_label)
        layout.addWidget(status)
        layout.addStretch()
        layout.addWidget(btn_clean)
        layout.addWidget(btn_direct)
        return card

    def _analysis_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("StepCard")
        layout = QVBoxLayout(card)

        title_label = QLabel("3. Surfaces && Volume")
        title_label.setObjectName("Header")
        blurb_label = QLabel(self.target.fit_blurb)
        blurb_label.setObjectName("SubHeader")
        blurb_label.setWordWrap(True)
        self.analysis_status = QLabel("Waiting for both scans.")
        self.analysis_status.setWordWrap(True)

        self.btn_analyze = QPushButton("Fit Surfaces && Compute Volume")
        self.btn_analyze.setObjectName("Primary")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.start_analysis)

        layout.addWidget(title_label)
        layout.addWidget(blurb_label)
        layout.addWidget(self.analysis_status)
        layout.addStretch()
        layout.addWidget(self.btn_analyze)
        return card

    def clean_scan(self, key: str):
        path, _ = QFileDialog.getOpenFileName(self, f"Select raw {self.target.name.lower()} CSV for {key}", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            volume, _, metadata = load_csv_as_volume(path)
        except Exception as e:
            QMessageBox.critical(self, "Load Failed", str(e))
            return

        wizard = SegmentationWizard(volume, Path(path).name, metadata, self.target)
        wizard.segmentation_complete.connect(lambda pts, k=key, p=path: self.set_scan(k, pts, p))
        self._windows.append(wizard)
        wizard.show()

    def load_clean_scan(self, key: str):
        path, _ = QFileDialog.getOpenFileName(self, f"Select cleaned {self.target.name.lower()} CSV for {key}", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            coords, _ = read_points_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Load Failed", str(e))
            return
        self.set_scan(key, coords.astype(float), path)

    def set_scan(self, key: str, points: np.ndarray, source: str):
        points = np.asarray(points, dtype=float)
        if len(points) < 12:
            QMessageBox.warning(self, "Not Enough Points", f"The {key} scan produced only {len(points)} points.")
            return
        self.scan_points[key] = points
        self.scan_status[key].setText(f"OK: {len(points):,} points\n{Path(source).name}")

        ready = all(v is not None for v in self.scan_points.values())
        self.btn_analyze.setEnabled(ready)
        self.analysis_status.setText("Ready - both scans loaded." if ready else "Waiting for both scans.")

    def start_analysis(self):
        wizard = AnalysisWizard(dict(self.scan_points), self.target)
        self._windows.append(wizard)
        wizard.show()


# ----------------------------------------------------------------------
# 9. Target Selection (first screen)
# ----------------------------------------------------------------------
class TargetSelectionWindow(QMainWindow):
    """Choose what to isolate, then open that target's pipeline."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BORIEK - Choose What to Segment")
        self.resize(700, 300)
        # Menus are kept so switching targets does not lose loaded scans.
        self._menus: dict[str, MainMenuWindow] = {}

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        header = QLabel("What would you like to segment?")
        header.setObjectName("Header")
        outer.addWidget(header)

        cards = QHBoxLayout()
        self.target_buttons: dict[str, QPushButton] = {}
        for target in TARGETS:
            cards.addWidget(self._target_card(target))
        outer.addLayout(cards, stretch=1)

    def _target_card(self, target: SegmentationTarget) -> QFrame:
        card = QFrame()
        card.setObjectName("StepCard")
        layout = QVBoxLayout(card)

        title = QLabel(target.name)
        title.setObjectName("Header")
        blurb = QLabel(target.blurb)
        blurb.setObjectName("SubHeader")
        blurb.setWordWrap(True)
        button = QPushButton(f"Segment {target.name}")
        button.setObjectName("Primary")
        button.clicked.connect(lambda _=False, t=target: self.open_pipeline(t))
        self.target_buttons[target.name] = button

        layout.addWidget(title)
        layout.addWidget(blurb)
        layout.addStretch()
        layout.addWidget(button)
        return card

    def open_pipeline(self, target: SegmentationTarget):
        menu = self._menus.get(target.name)
        if menu is None:
            menu = MainMenuWindow(target)
            menu.change_target_requested.connect(lambda m=menu: self.return_from(m))
            self._menus[target.name] = menu
        menu.show()
        self.hide()

    def return_from(self, menu: MainMenuWindow):
        self.show()
        menu.hide()


# ----------------------------------------------------------------------
# 10. Execution Entry Point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    apply_aero_theme(app)

    selection = TargetSelectionWindow()
    selection.show()
    sys.exit(app.exec())
