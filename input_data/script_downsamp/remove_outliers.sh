#!/usr/bin/env bash

in=${1:-merged.grd}
out=${2:-${in%.grd}_filtered.grd}
gmt grd2xyz "$in" -Z -s > merged_z.txt
gmt histogram merged_z.txt \
    -JX12c/8c \
    -R-15/15/0/10000 \
    -T-15/15/0.1 \
    -Bxaf+l"Pixel value" \
    -Byaf+l"Count" \
    -Ggray \
    -W0.5p \
    -N0 \
    -png merged_hist
# 1. 计算均值、标准差和上下限
stats=$(cat merged_z.txt | awk '
{
    x = $1
    n++

    delta = x - mean
    mean += delta / n
    M2 += delta * (x - mean)
}
END {
    if (n == 0) exit 1

    std = sqrt(M2 / n)

    printf "%.15g %.15g %.15g %.15g %d\n", \
        mean, std, mean - 5*std, mean + 5*std, n
}')

if [[ -z "$stats" ]]; then
    echo "Error: no valid pixels!"
    exit 1
fi

read -r mean std lower upper n <<< "$stats"

echo "================================"
echo "Input: $in"
echo "Valid pixels: $n"
echo "Mean: $mean"
echo "Std: $std"
echo "Lower: $lower"
echo "Upper: $upper"
echo "================================"

# 2. 去除异常值
gmt grdclip "$in" \
    -Sb"${lower}"/NaN \
    -Sa"${upper}"/NaN \
    -G"$out"

echo "Output: $out"
