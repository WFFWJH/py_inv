#!/bin/bash

if [ $# -lt 1 ]; then
    echo "Usage:"
    echo "  $0 file.grd [phase|rng|los|azi] [min max inc]"
    echo "  $0 file.txt [min max inc]"
    exit 1
fi

file="$1"
name=$(basename "${file%.*}")
ext="${file##*.}"

# ================= 色标参数 =================


    mode=${2:-azi}

    case "$mode" in
        phase)
            cpt=jet
            cmin=-pi; cmax=3.15; cinc=0.01
            label="phase (rad)"
            ;;
        los)
            cpt=polar
            cmin=-3000; cmax=3000; cinc=10
            label="LOS displacement (mm)"
            ;;
      	azi)
            cpt=polar
            cmin=-2; cmax=2; cinc=0.1
            #cmin=-3000; cmax=3000; cinc=10
            label="AZI offset (m)"
            ;;
	 rng)
            cpt=polar
            cmin=-2; cmax=2; cinc=0.1
            #cmin=-3000; cmax=3000; cinc=10
            label="RNG offset (m)"
            ;;
        *)
            echo "Mode must be phase or range"
            exit 1
            ;;
    esac

if [[ "$ext" == "grd" ]]; then
    if [ $# -eq 5 ]; then
        cmin=$3; cmax=$4; cinc=$5
    elif [ $# -ne 1 ] && [ $# -ne 2 ]; then
        echo "Usage: $0 file.grd [phase|range] [min max inc]"
        exit 1
    fi

else
    if [ $# -eq 5 ]; then
        cmin=$3; cmax=$4; cinc=$5
    elif [ $# -ne 1 ] && [ $# -ne 2 ]; then
        echo "Usage: $0 file.grd [phase|range] [min max inc]"
        exit 1
    fi


    cpt=jet
    # 读取文本前三列
    tmp=$(mktemp)
    trap 'rm -f "$tmp"' EXIT

    awk 'NF>=3 && $1!~/^#/ {
        printf "%.6f %.6f %s\n", $1, $2, $3
    }' "$file" > "$tmp"

    [ -s "$tmp" ] || { echo "No valid data"; exit 1; }

    # 自动计算绘图范围
    region=$(awk '
        NR==1 {xmin=xmax=$1; ymin=ymax=$2}
        {
            if ($1<xmin) xmin=$1
            if ($1>xmax) xmax=$1
            if ($2<ymin) ymin=$2
            if ($2>ymax) ymax=$2
        }
        END {
            printf "%.6f/%.6f/%.6f/%.6f",
            xmin-0.1, xmax+0.1, ymin-0.1, ymax+0.1
        }
    ' "$tmp")

fi

# ================= GMT 绘图 =================
rect2points() {
    echo "$1" | awk -F/ '{print $1,$3; print $2,$3; print $2,$4; print $1,$4}'
}

gmt begin "$name" png

    gmt makecpt -C"$cpt" -Do -T"$cmin/$cmax/$cinc" -Z

    if [[ "$ext" == "grd" ]]; then

        gmt basemap --MAP_FRAME_TYPE=plain -R"$file" -JM15c -Baf
        gmt grdimage "$file" -C
#	rect2points 93.67/94.05/32.24/32.51| gmt plot -L -W0.5p,black

    else

        gmt basemap --MAP_FRAME_TYPE=plain -R"$region" -JM15c -Baf
	#gmt grdgradient dem.grd -R"$region" -A135 -Gdem_gradient.grd -Nt
	#gmt grd2cpt dem_gradient.grd -Cgray -Z > gradient.cpt
	#gmt grdimage dem_gradient.grd -Cgradient.cpt -R"$region"
	gmt grdgradient dem.grd -R"$region" -A135 -Gdem_gradient.grd -Nt
	gmt grdimage dem_gradient.grd -Cgray -R"$region"
    	gmt makecpt -C"$cpt" -Do -T"$cmin/$cmax/$cinc" -Z 
	gmt plot "$tmp" -Sc0.1 -C
    fi

    if [[ "$mode" == "phase" ]]; then
    	gmt colorbar -D+h+e -S -Bapifpi+l"$label"
    else
    	gmt colorbar -D+h+e -S  -Baf+l"$label"
    fi
gmt end show
