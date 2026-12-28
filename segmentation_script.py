import vtk
import numpy as np
import os

# What to export: "diaphragm" or "ribcage"
TARGET = "diaphragm"
if TARGET not in ("diaphragm", "ribcage"):
    raise ValueError(f"Unknown TARGET: {TARGET!r}")

# Get the segmentation node (yours is named "Lung segmentation")
segNode = getNode('Lung segmentation')
seg = segNode.GetSegmentation()

# Make sure closed surface representations exist for all segments
segNode.CreateClosedSurfaceRepresentation()

# List every segment so you can confirm what's actually in there
# (should show your left/right lung segments, or however LungCTSegmenter/
# TotalSegmentator named them)
print("Segments found:")
for i in range(seg.GetNumberOfSegments()):
    segID = seg.GetNthSegmentID(i)
    print(f"  {segID}: {seg.GetSegment(segID).GetName()}")

# DIAPHRAGM: extract the inferior (bottom) surface of EVERY segment, then combine them
# into one point cloud. Since left/right lungs sit side-by-side (not
# stacked), binning by (X,Y) across both segments naturally keeps both
# hemidiaphragms separate in the output without any special-casing.
combined_bottom_surface = {}
all_coords = []

for i in range(seg.GetNumberOfSegments()):
    segID = seg.GetNthSegmentID(i)
    segName = seg.GetSegment(segID).GetName()

    polydata = vtk.vtkPolyData()
    segNode.GetClosedSurfaceRepresentation(segID, polydata)

    pts = polydata.GetPoints()
    if pts is None or pts.GetNumberOfPoints() == 0:
        print(f"  (skipping '{segName}' — no points found)")
        continue

    coords = np.array([pts.GetPoint(j) for j in range(pts.GetNumberOfPoints())])
    print(f"  '{segName}': Z min={coords[:,2].min():.1f}, max={coords[:,2].max():.1f}, mean={coords[:,2].mean():.1f}")
    all_coords.append(coords)

    xy_rounded = np.round(coords[:, :2]).astype(int)
    xy_tuples = [tuple(row) for row in xy_rounded]

    for j, xy in enumerate(xy_tuples):
        z = coords[j, 2]
        # Same direction convention as before — flip > to < if your printed
        # Z range shows the surface should come from the other extreme.
        if xy not in combined_bottom_surface or z > combined_bottom_surface[xy]:
            combined_bottom_surface[xy] = z

if TARGET == "diaphragm":
    result = np.array([[xy[0], xy[1], z] for xy, z in combined_bottom_surface.items()])
else:
    # RIBCAGE: the lung surface that lies against the ribs. Looking outward
    # from the middle of the chest, bin by (angle, Z) and keep the outermost
    # point in each bin, which drops the inner (heart-side) lung surfaces.
    pts = np.vstack(all_coords)
    center = (pts[:, :2].min(axis=0) + pts[:, :2].max(axis=0)) / 2.0
    d = pts[:, :2] - center
    radius = np.hypot(d[:, 0], d[:, 1])
    angle_bin = np.round(np.degrees(np.arctan2(d[:, 1], d[:, 0]))).astype(int) % 360
    z_bin = np.round(pts[:, 2]).astype(int)
    order = np.lexsort((-radius, z_bin, angle_bin))  # outermost first within each bin
    _, first = np.unique(np.column_stack([angle_bin, z_bin])[order], axis=0, return_index=True)
    result = pts[order[first]]

path = os.path.expanduser(f'~/Desktop/{TARGET}_surface.csv')
np.savetxt(path, result, delimiter=',', header='X,Y,Z', comments='')
print(f"\nExported {len(result)} combined {TARGET} points (both sides) to {path}")
