Feather: built-up wing, open bottom
CAD package feather
Wing: built up, bottom open; generated 2027-01-01 08:19 UTC from feather.json at git 5851a47.
Units: mm. Frames: the airplane's (x aft, y right, z up, origin at the wing root's leading edge); a wing half's
parts in parts/ sit on the right half, with the dihedral; the left half is their mirror image.

Parts: 175 flown (283 pieces with the left half's), 43 tooling and patterns. CAD mass of the flown parts as built 64.68 g; the mass model's all-up mass 66.94 g (it adds glue that has no part: see masses.txt; with it the CAD's all-up mass is 66.47 g).
Cricut mats: 5; nesting checked, no overlaps

What is in this folder:
  index.html              the design on one page: open this first
  bill-of-materials.csv   every part, with what to buy or cut it from
  drawings/               the drawing package: drawings.pdf, and each sheet as a picture
  cut/                    balsa mats for the Cricut: SVG, DXF, a picture and a legend of each
  print/                  3D-printed parts of the airplane (STL, on the bed as printed)
  templates/              hand-cut parts full size (SVG, DXF); board_plan.pdf is the building board's plan
  jig/                    the building jig's parts (printed/: STL)
  cad/                    the airplane (assembly) and each flown part (parts), as STEP, and masses.txt (the CAD's masses against the model's)
  feather-sim/            the flight simulator of the page's tab Fly
  analysis/               the numbers behind the page (JSON, CSV), the design's own two files, and avl (AVL and XFLR5)
  LICENSE.txt             Creative Commons Attribution 4.0: build it, change it, and share it, and name Peter Sharpe. What the simulator loads keeps its own (the page's tab Fly)
