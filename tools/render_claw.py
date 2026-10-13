import pyvista as pv

jaw_parts = [
    [-0.075, 0.01, 0.15, 0.30, 0.02, 0.24],
    
    [-0.075, 0.08, 0.26, 0.30, 0.14, 0.02],
    
    [-0.215, 0.08, 0.15, 0.02, 0.14, 0.24],
            
    [0.065, 0.08, 0.15, 0.02, 0.14, 0.24],
]

pl = pv.Plotter(title="Curved Clamshell Preview")

for part in jaw_parts:
    cx, cy, cz, sx, sy, sz = part
    # Match the actual jaw pivots: Y=+/-0.15, Z=0.05 (closed pose).
    cy = 0.15 - cy
    cz += 0.05
    
    # Left Hand (Blue)
    b1 = (cx-sx/2, cx+sx/2, cy-sy/2, cy+sy/2, cz-sz/2, cz+sz/2)
    pl.add_mesh(pv.Box(bounds=b1), color='#3498db', show_edges=True, opacity=0.8)
    
    # Right Hand (Orange, Y is mirrored)
    cy_flipped = -cy
    b2 = (cx-sx/2, cx+sx/2, cy_flipped-sy/2, cy_flipped+sy/2, cz-sz/2, cz+sz/2)
    pl.add_mesh(pv.Box(bounds=b2), color='#e67e22', show_edges=True, opacity=0.8)

# One stationary cap behind both jaws
pl.add_mesh(pv.Box(bounds=(-0.225, 0.075, -0.16, 0.16, 0.05, 0.07)),
            color='#95a5a6', show_edges=True, opacity=0.8)

pl.add_axes()
pl.show()