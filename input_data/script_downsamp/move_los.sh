#!/bin/bash

set -euo pipefail

# ============================================================
# Configuration
# ============================================================

BASE_DIR="$HOME/Baqen"
OUTPUT_DIR="$HOME/py_inv/input_data/Baqen"
MAT_SCRIPT="$HOME/py_inv/input_data/script_downsamp/mat_lltenude.py"


# ============================================================
# Function: process one dataset
# ============================================================

process_dataset() (
    local name="$1"
    local sample_dir="$2"
    local input_unit="${3:?Missing input unit (use mm or m)}"
    local input_file="${4:-}"
    local output_dir="$OUTPUT_DIR/$name"
    local lltenufile
    local tmp_mm_input=""
    local -a lltenufiles=()

    # Remove the temporary converted input even if a later command fails.
    trap 'if [[ -n "$tmp_mm_input" ]]; then rm -f -- "$tmp_mm_input"; fi' EXIT

    case "$input_unit" in
        mm|m) ;;
        *)
            echo "ERROR: Input unit must be 'mm' or 'm', got: $input_unit"
            exit 2
            ;;
    esac

    echo
    echo "============================================================"
    echo "Processing: $name"
    echo "Sample directory: $sample_dir"
    echo "LOS input unit: $input_unit"
    echo "Output directory: $output_dir"
    echo "============================================================"

    if [[ ! -d "$sample_dir" ]]; then
        echo "ERROR: Sample directory not found: $sample_dir"
        exit 4
    fi

    # Create output directory if it does not exist.
    mkdir -p "$output_dir"

    # Run the remaining work in a subshell so cd cannot change the caller's
    # working directory. This also keeps relative paths stable for later datasets.
    cd "$sample_dir"

    # --------------------------------------------------------
    # 1/5 - Convert lltenude to los_samp0.mat
    # --------------------------------------------------------
    echo "[1/5] Finding source .lltenude and creating los_samp0.mat ..."

    if [[ -n "$input_file" ]]; then
        lltenufile="$input_file"
        if [[ ! -f "$lltenufile" ]]; then
            echo "ERROR: Requested .lltenude file not found: $PWD/$lltenufile"
            exit 5
        fi
    else
        mapfile -t lltenufiles < <(
            find . -maxdepth 1 -type f -iname '*.lltenude' -print | sort -V
        )
        if (( ${#lltenufiles[@]} == 0 )); then
            echo "ERROR: No .lltenude file found in: $PWD"
            exit 5
        fi
        if (( ${#lltenufiles[@]} > 1 )); then
            echo "ERROR: Multiple .lltenude files found; specify one in the dataset list:"
            printf '  %s\n' "${lltenufiles[@]}"
            exit 5
        fi
        lltenufile="${lltenufiles[0]}"
    fi
    echo "  Using: $lltenufile"

    # The converter reads column 7 as the LOS observation. Convert that
    # column from millimetres to metres only for inputs explicitly marked mm.
    if [[ "$input_unit" == "mm" ]]; then
        tmp_mm_input=$(mktemp)
        awk -v OFS='\t' 'NF && $1 !~ /^#/ {$7=$7/1000} {print}' \
            "$lltenufile" > "$tmp_mm_input"
        python "$MAT_SCRIPT" "$tmp_mm_input" los_samp0.mat \
            --origin-lon 93.75 --origin-lat 32.5 --central-lon 93
        rm -f -- "$tmp_mm_input"
        tmp_mm_input=""
    else
        python "$MAT_SCRIPT" "$lltenufile" los_samp0.mat --origin-lon 93.75 --origin-lat 32.5 --central-lon 93
    fi

    mv los_samp0.mat "$output_dir/"
    echo "  Created: $output_dir/los_samp0.mat"

    # --------------------------------------------------------
    # 2/5 - Convert LOS grid and sample DEM
    # --------------------------------------------------------
    echo "[2/5] Extracting LOS pixels and sampling the DEM ..."

    demfile="../dem.grd"
    losfile="los_cut.grd"
    search_dir="../"

    if [[ ! -f "$losfile" ]]; then
        echo "ERROR: LOS file '$losfile' not found in: $PWD"
        exit 4
    fi

    if [[ ! -f "$demfile" ]]; then
        echo "ERROR: DEM file '$demfile' not found: $PWD/$demfile"
        exit 4
    fi

    # Derive output names from los_cut.grd while keeping the .grd suffix in place.
    basename=$(basename "$losfile")
    base="${basename%.*}"

    f_ll="${base}.ll"
    f_llt="${base}.llt"
    f_lld="${base}.lld"
    f_lltenu="${base}.lltenu"
    f_lltenud="${base}.lltenud"

    echo "  Input LOS: $losfile"
    echo "  Input DEM: $demfile"
    echo "  Will create: $f_lltenud"

    # grd2xyz converts the LOS grid into x/y/LOS rows and skips no-data pixels
    # with -s. This text file is the source of all subsequent coordinate joins.
    if [[ "$input_unit" == "mm" ]]; then
        # Convert the grid's LOS column while writing a distinct output file;
        # redirecting back to the input file would truncate it before awk reads.
        gmt grd2xyz "$losfile" -s |
            awk -v OFS='\t' '{$3=$3/1000; print}' > "$f_lld"
    else
        gmt grd2xyz "$losfile" -s > "$f_lld"
    fi

    # Keep only longitude and latitude for DEM sampling.
    awk -v OFS=$'\t' '{print $1, $2}' "$f_lld" > "$f_ll"

    # Append the DEM elevation from the grid to each longitude/latitude row.
    gmt grdtrack "$f_ll" -G"$demfile" > "$f_llt"
    echo "  DEM sampling complete: $f_llt"

    # --------------------------------------------------------
    # 3/5 - Find PRM and run SAT_look
    # --------------------------------------------------------
    echo "[3/5] Finding PRM file and running SAT_look ..."

    prmfile=$(find "$search_dir" -maxdepth 1 \( -type f -o -type l \) -iname '*.prm' -print | sort -V | head -n 1 || true)
    if [[ -z "$prmfile" ]]; then
        echo "ERROR: No .prm file found in: $PWD/$search_dir"
        exit 5
    fi

    count_prm=$(find "$search_dir" -maxdepth 1 \( -type f -o -type l \) -iname '*.prm' -print | wc -l)
    if (( count_prm > 1 )); then
        echo "  Warning: multiple .prm files found; using first: $prmfile"
    else
        echo "  Found PRM: $prmfile"
    fi

    SAT_look "$prmfile" < "$f_llt" > "$f_lltenu"
    echo "  SAT_look complete: $f_lltenu"

    # Validate the geometry table before joining LOS values.
    # SAT_look should provide at least six columns for the sample point table.
    if ! awk 'NF >= 6 {valid++} END {exit(valid > 0 ? 0 : 1)}' "$f_lltenu"; then
        echo "ERROR: $f_lltenu contains no valid SAT_look rows with at least six columns."
        exit 6
    fi

    # Convert the x/y plus DEM and east/north/up direction columns into grids.
    awk '{print $1,$2,$3}' "$f_lltenu" | gmt xyz2grd -R"$losfile" -Gdem_low.grd
    awk '{print $1,$2,$4}' "$f_lltenu" | gmt xyz2grd -R"$losfile" -Glook_e.grd
    awk '{print $1,$2,$5}' "$f_lltenu" | gmt xyz2grd -R"$losfile" -Glook_n.grd
    awk '{print $1,$2,$6}' "$f_lltenu" | gmt xyz2grd -R"$losfile" -Glook_u.grd
    echo "  Geometry grids created: dem_low.grd, look_e.grd, look_n.grd, look_u.grd"

    # --------------------------------------------------------
    # 4/5 - Append LOS values and validate row alignment
    # --------------------------------------------------------
    echo "[4/5] Appending LOS values to create $f_lltenud ..."

    # A direct paste would silently corrupt data if the point lists diverge.
    # Reject mismatched row counts rather than writing a partially invalid table.
    count_lld=$(wc -l < "$f_lld")
    count_lltenu=$(wc -l < "$f_lltenu")
    if (( count_lld != count_lltenu )); then
        echo "ERROR: Row-count mismatch:"
        echo "  $f_lld:      $count_lld rows"
        echo "  $f_lltenu:   $count_lltenu rows"
        exit 6
    fi

    paste \
        <(tr -d '\r' < "$f_lltenu") \
        <(tr -d '\r' < "$f_lld" | awk -v OFS=$'\t' '{print $NF}') \
        > "$f_lltenud"

    echo "  Created and verified: $f_lltenud ($count_lld rows)"

    # Intermediate text files are no longer needed after the final table is made.
    rm "$f_ll" "$f_lld" "$f_llt" "$f_lltenu"
    echo "  Removed intermediate text files."

    # --------------------------------------------------------
    # 5/5 - Move/copy final outputs
    # --------------------------------------------------------
    echo "[5/5] Collecting final outputs in $output_dir ..."

    # Move the four satellite-geometry grids and the low-resolution DEM grid.
    shopt -s nullglob
    look_files=(look_*.grd)

    if (( ${#look_files[@]} > 0 )); then
        mv "${look_files[@]}" "$output_dir/"
        echo "  Moved: ${look_files[*]}"
    else
        echo "  Warning: no look_*.grd files found."
    fi

    if [[ -f dem_low.grd ]]; then
        mv dem_low.grd "$output_dir/"
        echo "  Moved: dem_low.grd"
    else
        echo "  Warning: dem_low.grd was not created."
    fi

    # Preserve los_cut.grd as the cleaned/detrended LOS grid at the result location.
    if [[ -f "$losfile" ]]; then
        cp "$losfile" "$output_dir/los_clean_detrend.grd"
        echo "  Copied: los_cut.grd -> los_clean_detrend.grd"
    else
        echo "  Warning: los_cut.grd was not found."
    fi

    echo "  Final point table retained in sample directory: $PWD/$f_lltenud"

    echo "============================================================"
    echo "Completed: $name"
    echo "============================================================"
)


# ============================================================
# Dataset list
# ============================================================

echo "Starting LOS data processing."

process_dataset \
    "A143/LOS" \
    "$BASE_DIR/S1D/T143/merge/sample" \
    mm \
    s1d_143a.lltenude

process_dataset \
    "A70/LOS" \
    "$BASE_DIR/S1D/T70/merge/sample" \
    mm \
    s1d_70a.lltenude

process_dataset \
    "D77/LOS" \
    "$BASE_DIR/S1D/T77/merge/sample" \
    mm \
    s1d_77d.lltenude

process_dataset \
    "A112n/LOS" \
    "$BASE_DIR/NISAR/T112/LA/intf/2026291_2026303/sample" \
    m \
    los_ll_cut_py.lltenude
process_dataset \
    "A112n/AZI" \
    "$BASE_DIR/NISAR/T112/LA/intf/2026291_2026303/sample_azi" \
    m \
    azi_cut.lltenude
process_dataset \
    "A112n/RNG" \
    "$BASE_DIR/NISAR/T112/LA/intf/2026291_2026303/sample_rng" \
    m \
    rng_112a.lltenude
process_dataset \
    "D91n/LOS" \
    "$BASE_DIR/NISAR/T91/LA/intf/2026290_2026302/sample" \
    mm \
    nisar_d91.lltenude
process_dataset \
    "D91n/AZI" \
    "$BASE_DIR/NISAR/T91/LA/intf/2026290_2026302/sample_azi" \
    m \
    azi_cut1.lltenude
process_dataset \
    "D91n/RNG" \
    "$BASE_DIR/NISAR/T91/LA/intf/2026290_2026302/sample_rng" \
    m \
    rng_91d.lltenude
echo
echo "============================================================"
echo "All datasets completed successfully."
echo "============================================================"
