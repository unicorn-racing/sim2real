#!/usr/bin/env bash
# Outlines + photo textures of the weighed parts of the carbon-plate car (2026-11-25). ROIs (original photo px) and scales
# (px/mm, ruler_scale.py on each photo's 1 mm ticks) as recorded in the results README.
#   PY=<python with cv2> scripts/car/extract_parts.sh <photos dir> <out dir>
set -euo pipefail
P=$1; O=$2; PY=${PY:-python}
E="$PY $(dirname "$0")/part_outline.py"
$E $P/img19.jpg --scale 8.57 --roi 140 760 1045 1175 --mode blue  --name a_arm          --out $O
$E $P/img06.jpg --scale 6.50 --roi 450 1170 888 1428 --mode grabcut --name motor_mount   --out $O
$E $P/img07.jpg --scale 5.89 --roi 445 1050 712 1522 --mode grabcut --name diff_mount    --out $O
$E $P/img08.jpg --scale 6.28 --roi 562 1268 655 1556 --mode grabcut --name h_bracket     --out $O
$E $P/img11.jpg --scale 8.05 --roi 583 705 638 1442  --mode grabcut --name rail          --out $O
$E $P/img16.jpg --scale 10.6 --roi 190 860 648 1386  --mode blue    --name bellcrank_8   --out $O
$E $P/img17.jpg --scale 9.92 --roi 130 1060 745 1320 --mode blue    --name bellcrank_12  --out $O
$E $P/img13.jpg --scale 8.96 --roi 310 1165 442 1455 --mode grabcut --name l_bracket     --out $O
$E $P/img14.jpg --scale 4.243 --roi 390 1085 800 1170 --mode blue   --name front_bulkhead --out $O
$E $P/img15.jpg --scale 4.739 --roi 320 840 915 995  --mode blue    --name rear_bulkhead  --out $O
$E $P/img15.jpg --scale 4.739 --roi 515 670 695 960  --mode dark    --name rear_gearbox   --out $O
