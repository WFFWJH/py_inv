#!/bin/bash 


cleanup() {
    trap - SIGINT SIGTERM

    echo
    echo "[STOP] Terminating all child processes..."

    jobs -pr | xargs -r kill

    wait

    exit 1
}

trap cleanup SIGINT SIGTERM

find_best_divisor() {
    local x=$1 q=$2
    local lo=$((x/(q+1)+1))
    local hi=$((x/q))

    for ((d=hi; d>=lo && d>hi-4; d--)); do
        printf "/ %d = %d ... %d\n" "$d" "$q" "$((x%d))"
    done
}

# =========================
# Usage
# =========================
if [[ $# -lt 2 || $# -gt 6 ]]; then
    echo "Usage: $0 [a|aa|filter|test|r] [0|1] [nx] [ny] [xsearch] [ysearch]"
    echo ""
    echo "  First argument:"
    echo "    a - run make_a_offset.csh"
    echo "    aa - run new make_a_offset.csh"
    echo "    filter - run filter"
    echo "    r - run make_r_offset.csh"
    echo ""
    echo "  Second argument:"
    echo "    0 - disable xcorr"
    echo "    1 - enable xcorr"
    echo ""
    echo "  Optional:"
    echo "    nx ny xsearch ysearch"
    echo "    default: 4096 16384 16 16"
    exit 1
fi

# =========================
# Parse arguments
# =========================
mode="$1"
xcorr_flag="$2"

nx="${3:-4096}"
ny="${4:-8192}"
xsearch="${5:-32}"
ysearch="${6:-128}"

direction="${7:-both}"
# =========================
# Select program
# =========================
case "$mode" in
     a)
        program="make_a_offset.csh"
        ;;
   aa)
        program="/home/ffan/ALOS2/D200/make_a_offset.csh"
        #program="/home/ffan/A143/make_a_offset.csh"
        ;;
    r)
        program="make_r_offset.csh"
        ;;
    *)
        echo "ERROR: Invalid mode '$mode'"
        echo "Use 'a' or 'r'"
        exit 1
        ;;
esac

# =========================
# Check xcorr flag
# =========================
if [[ "$xcorr_flag" != "0" && "$xcorr_flag" != "1" ]]; then
    echo "ERROR: Invalid xcorr flag '$xcorr_flag'"
    echo "Use 0 or 1"
    exit 1
fi

# =========================
# Folder list
# =========================
#folders=( F1 F2 F3)
#folders=( LA)
folders=( F3 F4 F5 )

pids=()
# =========================
# Main loop
# =========================
for folder in "${folders[@]}"; do

    # Check folder
    if [[ ! -d "$folder" ]]; then
        echo "[skip] Folder not found: $folder"
        continue
    fi

    if [[ ! -d "$folder/SLC" ]]; then
        echo "[skip] Subfolder not found: $folder/SLC"
        continue
    fi

    echo "===================================="
    echo "Processing folder: $folder"
    echo "===================================="

    # Find PRM files
    mapfile -t prm_files < <(
        find "$folder/SLC/" -maxdepth 1 -type f -name "*.PRM" | sort
    )

    if [[ ${#prm_files[@]} -lt 2 ]]; then
        echo "[ERROR] Less than two PRM files in $folder/SLC"
        continue
    fi

    prm1=$(basename "${prm_files[0]}")
    prm2=$(basename "${prm_files[1]}")

    echo "PRM1 = $prm1"
    echo "PRM2 = $prm2"
echo $prm1
num_valid_az=$(awk '/num_valid_az/ {print $3}' "$folder/SLC/$prm1")
num_rng_bins=$(awk '/num_rng_bins/ {print $3}' "$folder/SLC/$prm1") 
# nx=$(awk '/num_rng_bins/ {print int($3/4)}' "$folder/SLC/$prm1") 
# ny=$(awk '/num_valid_az/ {print int($3/6)}' "$folder/SLC/$prm1")
echo $num_rng_bins
echo $num_valid_az

PRF=$(grep PRF "$folder/SLC/$prm1" | awk -F"=" '{print $2}')
SC_vel=$(grep SC_vel "$folder/SLC/$prm1" | awk -F"=" '{print $2}')
earth_radius=$(grep earth_radius "$folder/SLC/$prm1" | awk -F"=" '{print $2}')
SC_height=$(grep -w "SC_height" "$folder/SLC/$prm1" | awk -F"=" '{print $2}')
rng_samp_rate=$(grep rng_samp_rate "$folder/SLC/$prm1" | head -1 | awk '{print $3}')

# Compute the ground velocity from the effective velocity using equation B12

ground_vel=$(echo "$SC_vel $earth_radius $SC_height" | awk '{print $1/sqrt(1+$3/$2)}')
echo "ground velocity: $ground_vel"
azi_size=$(echo "$ground_vel $PRF" | awk '{printf "%10.3f", $1/$2}')
echo "azi pixel size: $azi_size"
rng_size=$(echo "$rng_samp_rate" | awk '{printf "%.6f", 299792458.0/$1/2}')
echo "rng pixel size: $rng_size"

nx_list=$(find_best_divisor $(($num_rng_bins  - 6 * $xsearch))  8)
echo "$nx_list"
nx=$(awk 'NR==1{print ($2 - 3)}' <<< "$nx_list")
echo "azimuth direction"
ny_list=$(find_best_divisor $(($num_valid_az  - 6 * $ysearch)) 32)
echo "$ny_list"
ny=$(awk 'NR==1{print ($2 - 1)}' <<< "$ny_list")
#ny=$(( $num_valid_az/6 ))
echo $nx
echo $ny

      (
    cd "$folder" || exit 1

    echo ""
    echo "Running:"

    cmd=( "$program"
          "$prm1"
          "$prm2"
          "$nx"
          "$ny"
          "$xsearch"
          "$ysearch"
          "$xcorr_flag"
 	  "$direction" )

    printf '%q ' "${cmd[@]}"
    echo ""

    if "${cmd[@]}"; then
        echo "[OK] $program finished in $folder"
    else
        echo "[ERROR] $program failed in $folder"
    fi
) &
pid=$!
pids+=("$pid")
echo "Started $folder PID=$pid"
done
#wait

for pid in "${pids[@]}"; do

    if wait "$pid"; then
        echo "PID $pid finished successfully"
    else
        echo "PID $pid failed"
    fi

done

echo "make_offset done"
#
#if [[ "$mode" == "filter" ]]; then
#	../collect_offset.csh a 
#else
#	../collect_offset.csh aa 
#fi
#echo "collect done"
#cd collected_offsets
#../../merge_offset_op.sh
#echo "All done."
#if [[ "$mode" == "filter" ]]; then
#    echo "Run HightPass Filter"
#    ../../h_filter.sh
#fi
#

