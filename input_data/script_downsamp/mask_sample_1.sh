#!/bin/bash
#
#
set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 file.grd"
    exit 1
fi

input="$1"
prefix="${input%.grd}"

buffer="${prefix}_buffer.txt"
mask="${prefix}_mask.grd"
mask1="${prefix}_mask1.grd"
#mask2="${prefix}_mask2.grd"
#mask3="${prefix}_mask3.grd"

rect2points() {
    echo "$1" | awk -F/ '{print $1,$3; print $2,$3; print $2,$4; print $1,$4}'
}
#azi_91 93.740035 32.590891
# 94.000249 32.227471
# rng_91 [ADD] 93.618656 32.576889
# 94.002733 32.259333
# azi_112 [ADD] 93.676495 32.510021
#[ADD] 94.052738 32.243714
#rng_112 [ADD] 93.728374 32.544433
#[ADD] 94.104339 32.260618
rect2points 93.72/94.10/32.26/32.54 | gmt grdmask -R"$input" -NNaN/1/1 -G"$mask"

#gmt spatial poly.txt -Sb0.25 -fg > "$buffer"

#gmt grdmask "$buffer" -R"$input" -N1/0/0 -G"$mask"

#gmt spatial poly.txt -Sb0.5 -fg > "$buffer"
#
#gmt grdmask "$buffer" -R"$input" -N1/0/0 -G"$mask2"
#
#gmt grdmath "$mask" "$mask2" SUB = "$mask3"

gmt grdmath "$mask" ISNAN   0 NAN = "$mask1"
#gmt grdmath "$mask3" 0 NAN = "$mask3"
#gmt grdmath "$mask2" 0 NAN = "$mask2"
 
#./pplot.sh "$mask"
#./pplot.sh "$mask3"
#./pplot.sh "$mask2"
#exit 1


gmt grdmath "$input" "$mask" MUL = "${prefix}_0.grd"

#python sample.py "${prefix}_out.grd" 500 50 10 1 0 1
python sample.py "${prefix}_0.grd" 400 10 3 1 0 1

gmt grdmath "$input" "$mask1" MUL = "${prefix}_1.grd"

#python sample.py "${prefix}_out.grd" 500 50 10 1 0 1
python sample.py "${prefix}_1.grd" 200 20 15 1 0 1


#python sample.py "${prefix}_in.grd" 1000 20 5 1 0 1
#
#gmt grdmath "$input" "$mask3" MUL = "${prefix}_3.grd"
#
#python sample.py "${prefix}_3.grd" 200 50 10  1 0 1
#
#gmt grdmath "$input" "$mask2" MUL = "${prefix}_2.grd"
#
#python sample.py "${prefix}_2.grd" 150 60 18 1 0 1
#
#cat "${prefix}_1_py.llde" "${prefix}_2_py.llde" "${prefix}_3_py.llde"> "${prefix}.llde"
cat "${prefix}_0_py.llde" "${prefix}_1_py.llde"> "${prefix}.llde"

./plot.sh "${prefix}_0_py.llde" rng -0.5 0.5 0.1
./plot.sh "${prefix}_1_py.llde" rng -0.5 0.5 0.1
./plot.sh "${prefix}.llde" rng -0.5 0.5 0.1

#gmt spatial fault1.txt -Sb0.15 -fg > buffer.txt
#gmt grdmask buffer.txt -R"$1" -N1/NaN/NaN -Gmask.grd
#gmt grdmath $1 mask.grd MUL =  "${1%.grd}_out.grd"
#
#python sample.py "${1%.grd}_out.grd" 500 50 10 1 0 1
#
#gmt grdmath mask.grd ISNAN 0 NAN = mask1.grd
#gmt grdmath $1 mask1.grd MUL =  "${1%.grd}_in.grd"
#
#python sample.py "${1%.grd}_in.grd" 1000 20 5 1 0 1
#
#cat "${1%.grd}_in_py.llde" > "${1%.grd}.llde" 
#cat "${1%.grd}_out_py.llde" >> "${1%.grd}.llde" 
#
#./pplot.sh "${1%.grd}.llde"
#./pplot.sh "${1%.grd}_in_py.llde"
#./pplot.sh "${1%.grd}_out_py.llde"

