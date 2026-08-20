import vtk
import numpy as np
import os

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

# Extract the inferior (bottom) surface of EVERY segment, then combine them
# into one point cloud. Since left/right lungs sit side-by-side (not
# stacked), binning by (X,Y) across both segments naturally keeps both
# hemidiaphragms separate in the output without any special-casing.
combined_bottom_surface = {}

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

    xy_rounded = np.round(coords[:, :2]).astype(int)
    xy_tuples = [tuple(row) for row in xy_rounded]

    for j, xy in enumerate(xy_tuples):
        z = coords[j, 2]
        # Same direction convention as before — flip > to < if your printed
        # Z range shows the surface should come from the other extreme.
        if xy not in combined_bottom_surface or z > combined_bottom_surface[xy]:
            combined_bottom_surface[xy] = z

result = np.array([[xy[0], xy[1], z] for xy, z in combined_bottom_surface.items()])

path = os.path.expanduser('~/Desktop/diaphragm_surface.csv')
np.savetxt(path, result, delimiter=',', header='X,Y,Z', comments='')
print(f"\nExported {len(result)} combined points (both hemidiaphragms) to {path}")
