#!/bin/csh -f
#       $Id$
# Script to drive the xcorr to do the azimuthal pixel-tracking
# Originated by Matt Wei, April 19, 2010
# Rewrote by Kang Wang 
# Last update: Aug. 09, 2013
#
# Revised by Xiaohua Xu, Nov 15, 2013: adding some pre_proc, redefined some parameters, add blockmedian, 
# add shaded part, delete some redundant lines, easier to use
#
# Revised by David Sandwell, Dec 28, 2018: corrected azi pixel size using ground velocity and added more comments
#
if ($#argv != 8) then
   echo ""
   echo "Usage: make_a_offset.csh Master.PRM Aligned.PRM nx ny xsearch ysearch do_xcorr direction"
   echo ""
   echo "       nx - number of offsets to compute in the range direction (~num_rng/4)  "
   echo "       ny - number of offsets to compute in the azimuth direction (~num_az/6)  "
   echo "       xsearch - size of correlation window in range (e.g., 16) "
   echo "       ysearch - size of correlation window in azimuth (e.g., 16) "
   echo "       do_xcorr - 1-recalculate xcorr; 0-use results from previous xcorr"
   echo "       direction - azi: azimuth offset; rng: range offset; both: both offset"
   echo ""
   exit 1
endif
echo "make_a_offset.csh" $1 $2 $3 $4 $5 $6 $7
#
set master = $1
set aligned = $2
set nx = $3
set ny = $4
set xsearch = $5
set ysearch = $6
set do_xcorr = $7
set direction = $8

if ("$direction" != "azi" && "$direction" != "rng" && "$direction" != "both") then
    echo "ERROR: direction must be azi or rng or both"
    exit 1
endif
#
# pre_proc needed files
#
cd intf/*/
mkdir offset
cd offset
#cp ../../../raw/$1 .
#cp ../../../raw/$2 .
cp ../../../SLC/$1 .
cp ../../../SLC/$2 .
#
ln -s ../../../SLC/*.SLC .
ln -s ../../../topo/trans.dat
ln -s ../../../topo/dem.grd
#
set PRF = `grep PRF $master |awk -F"=" '{print $2}'`
set SC_vel = `grep SC_vel $master|awk -F"=" '{print $2}'`
set earth_radius = `grep earth_radius $master|awk -F"=" '{print $2}'`
set SC_height = `grep SC_height $master|awk -F"=" '{print $2}'`
set rng_samp_rate = `grep rng_samp_rate $master | head -1 | awk '{print $3}'` 
#
#  compute the ground velocity from the effrctive velocity using equation B12
#
set ground_vel = `echo $SC_vel $earth_radius $SC_height | awk '{print $1/sqrt(1+$3/$2)} '`
echo "ground velocity: " $ground_vel
set azi_size = `echo $ground_vel $PRF|awk '{printf "%10.3f",$1/$2}' `
echo "azi pixel size", $azi_size
set rng_size = `echo $rng_samp_rate | awk '{printf "%.6f", 299792458.0/$1/2}' `
echo "rng pixel size", $rng_size
#
# these SLC's are already aligned so reset all the offsets to zero
#
update_PRM $master rshift 0
update_PRM $master sub_int_r 0
update_PRM $master stretch_r 0.0
update_PRM $master a_stretch_r 0.0
update_PRM $master ashift 0
update_PRM $master sub_int_a 0.0
update_PRM $master stretch_a 0.0
update_PRM $master a_stretch_a 0.0
update_PRM $aligned rshift 0
update_PRM $aligned sub_int_r 0
update_PRM $aligned stretch_r 0.0
update_PRM $aligned a_stretch_r 0.0
update_PRM $aligned ashift 0
update_PRM $aligned sub_int_a 0.0
update_PRM $aligned stretch_a 0.0
update_PRM $aligned a_stretch_a 0.0 
#
# make azimuth offset if do_xcorr = 1
#
if ($do_xcorr == 1 ) xcorr $master $aligned -nx $nx -ny $ny -xsearch $xsearch -ysearch $ysearch -noshift
#
# ********assume all offsets are less than 1. pixels 
# ********edit the following line
#
if ("$direction" == "both") then
    set directions = ( azi rng )
else
    set directions = ( $direction )
endif
# common part
gmt grdgradient dem.grd -Gtmp.grd -A325 -Nt.5
gmt grdmath tmp.grd .5 ADD = dem_grd.grd
set r_topo = `gmt grdinfo dem.grd -T100`
gmt makecpt -Cgray -T-1/1/.1 -Z > topo.cpt

if ( ! -f "corr.llo") then
# correlation mask
	gmt grd2xyz -s ../corr.grd > corr.xyz
	proj_ra2ll_ascii.csh trans.dat corr.xyz corr.llo
endif
#
# process each direction
#
foreach dir ($directions)
    if ("$dir" == "azi") then
        set offset_size = $azi_size
        awk '{if ($4>-1.1 && $4<1.1 && $5>10 ) print $1,$3,$4,$5}' freq_xcorr.dat > azi.dat
    else
        set offset_size = $rng_size
        #awk '{if ($2>-1.1 && $2<1.1) print $1,$3,$2,$5}' freq_xcorr.dat > azi.dat
        awk '{if ($2>-1.1 && $2<1.1 && $5>10 ) print $1,$3,$2,$5}' freq_xcorr.dat > azi.dat
    endif

    echo ""
    echo "======================================"
    echo "Processing $dir offset"
    echo "======================================"

# 
# do a block median on the offset data and grid the results
#
set xmin = `gmt gmtinfo azi.dat -C |awk '{print $1}'`
set xmax = `gmt gmtinfo azi.dat -C |awk '{print $2}'`
set ymin = `gmt gmtinfo azi.dat -C |awk '{print $3}'`
set ymax = `gmt gmtinfo azi.dat -C |awk '{print $4}'`
#
set xinc = `echo $xmax $xmin $nx |awk '{printf "%d", ($1-$2)/($3-1)}'`
set yinc = `echo $ymax $ymin $ny |awk '{printf "%d", ($1-$2)/($3-1)}'`
#
set xinc = `echo $xinc | awk '{print $1*12}'`
set yinc = `echo $yinc | awk '{print $1*12}'`
echo "xinc:"$xinc"  yinc:"$yinc
#
gmt blockmedian azi.dat -R$xmin/$xmax/$ymin/$ymax  -I${xinc}+e/${yinc}+e -Wi | awk '{print $1, $2, $3}'  > azi_b.dat
gmt xyz2grd azi_b.dat -R$xmin/$xmax/$ymin/$ymax  -I${xinc}+e/${yinc}+e -Gaoff.grd 
    set grid = "${dir}_offset.grd"
    set llgrid = "${dir}_offset_ll.grd"
    set maskgrid = "${dir}_offset_mask.grd"
    set cpt = "${dir}off.cpt"
    set ps = "${dir}off_ll.ps"
#gmt grdmath aoff.grd $azi_size MUL = azi_offset.grd
gmt grdmath aoff.grd $offset_size MUL = $grid
#

# project to lon/lat coordinates
#
proj_ra2ll_ascii.csh trans.dat azi_b.dat aoff.llo
#
set xmin2 = `gmt gmtinfo aoff.llo -C |awk '{print $1}'`
set xmax2 = `gmt gmtinfo aoff.llo -C |awk '{print $2}'`
set ymin2 = `gmt gmtinfo aoff.llo -C |awk '{print $3}'`
set ymax2 = `gmt gmtinfo aoff.llo -C |awk '{print $4}'`
#
set xinc2 = `echo $xmax2 $xmin2 $nx |awk '{printf "%12.5f", ($1-$2)/($3-1)}'`
set yinc2 = `echo $ymax2 $ymin2 $ny |awk '{printf "%12.5f", ($1-$2)/($3-1)}'`
set xinc2 = `echo $xinc2 | awk '{print $1*12}'`
set yinc2 = `echo $yinc2 | awk '{print $1*12}'`
#
echo "xinc2:"$xinc2"  yinc2:"$yinc2
#
gmt xyz2grd aoff.llo -R$xmin2/$xmax2/$ymin2/$ymax2  -I${xinc2}+e/${yinc2}+e -r -fg -Gaoff_ll.grd
gmt grdmath aoff_ll.grd $offset_size MUL = $llgrid

set x1 = `gmt grdinfo $llgrid -C |awk '{print $2 }'`
set x2 = `gmt grdinfo $llgrid -C |awk '{print $3 }'`
#
set y1 = `gmt grdinfo $llgrid -C |awk '{print $4 }'`
set y2 = `gmt grdinfo $llgrid -C |awk '{print $5 }'`
#
set xlim = `echo $x2 $x1|awk '{print $1-$2}'`
set ylim = `echo $y2 $y1|awk '{print $1-$2}'`
#
set length = 20 
set width = 16
#
set scl1 = `echo $ylim $length | awk '{print $2/$1 }' `
set scl2 = `echo $xlim $width | awk '{print $2/$1}'`
set scl = `echo $scl1 $scl2 | awk '{if ($1<$2) {print $1} else {print $2} }'`
#
set bounds = `gmt grdinfo -I- $llgrid`
#
gmt gmtdefaults -Ds > gmt.conf
gmt set MAP_FRAME_TYPE plain

# corr mask
set corr_threshold = 0.05
echo " corr mask  threshold = "$corr_threshold
gmt xyz2grd corr.llo -R$xmin2/$xmax2/$ymin2/$ymax2 -I${xinc2}+e/${yinc2}+e -r -fg -Gcorr_ll_${dir}.grd
gmt grdmath corr_ll_${dir}.grd $corr_threshold GE 0 NAN = corr_mask.grd 

gmt psbasemap -Baf -BWSne -Jm$scl"c" $bounds -K -P > $ps
gmt grdimage dem_grd.grd -J -R -Ctopo.cpt -K -O -Q >> $ps
#gmt grdimage azi_offset_ll.grd -Is_dem_grd.grd -J -R -Cazioff.cpt -Q -K -O >> azioff_ll.ps
#gmt grdmath corr_mask.grd azi_offset_ll.grd MUL = azi_offset_mask.grd -V
gmt grdmath corr_mask.grd $llgrid MUL = $maskgrid  -V
#gmt grdfilter azi_offset_mask.grd -D2 -Fg50+h -Ghighpass.grd -V
#gmt grdmath highpass.grd 4 LE 0 NAN = mask1.grd  
#gmt grdmath highpass.grd -4 GE 0 NAN = mask2.grd
#gmt grdmath highpass.grd mask1.grd MUL mask2.grd MUL = highpass_mask.grd  
#
#gmt grdimage highpass_mask.grd -J -R -Cazioff.cpt -Q -K -O >> azioff_ll.ps
gmt grd2cpt $maskgrid -Cpolar -E30 -D > $cpt
gmt grdimage $maskgrid -J -R -C$cpt -Q -K -O >> $ps
gmt pscoast -N3/2p -W1/1p -Slightblue -J -R -K -O -Df -I1 >> $ps
gmt psscale -R$llgrid -J -DJTC+w5c/0.35c+e -C$cpt -Bxaf -By+lm -O >> $ps 
gmt psconvert $ps -P -Tg -Z
    echo "Output: ${dir}off_ll.png"
    echo "Grid:   $llgrid"
end
#
rm -f tmp.grd aoff_ll.grd aoff.grd aoff.llo azi.dat azi_b.dat
rm -f dem_grd.grd grey_tmp.cpt ps2rast* raln* ralt* s_dem.grd temp.dat topo.cpt
#rm -f corr.xyz corr.llo corr_ll.grd corr_mask.grd
