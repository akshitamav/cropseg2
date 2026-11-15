#!/usr/bin/env bash
# Downloads Sen1Floods11 and S1S2-Water into datasets_download/datasets/
# To run:  ./datasets_download/download_datasets.sh      (run again after a stop, it continues)
# Needs wget, unzip, gsutil, md5sum
# GEOID-Flood is not downloaded here: use the authors' get_data.py (https://github.com/links-ads/geoid-flood)
#   with --tree geoid-flood-heldout --layer s1grd s2l2a label, into /big/datasets/geoid-flood/
set -euo pipefail

DEST="$(cd "$(dirname "$0")" && pwd)/datasets"

# Downloads a zip, checks its md5 against the one the record publishes, unzips it, deletes the zip. A finished zip is skipped
# A wrong md5 stops the script (set -e): delete that zip and run again
get_zip() { # get_zip <url> <folder> <md5>
  zip="$2/$(basename "$1")"
  [[ -f "$zip.done" ]] && return
  wget -c -P "$2" "$1"
  echo "$3  $zip" | md5sum -c -
  unzip -q -o "$zip" -d "$2"
  rm "$zip"
  touch "$zip.done"
}

# Sen1Floods11: SAR, optical, labels and the split files
for sub in data/flood_events/HandLabeled/S1Hand data/flood_events/HandLabeled/S2Hand data/flood_events/HandLabeled/LabelHand splits/flood_handlabeled; do
  mkdir -p "$DEST/sen1floods11/v1.1/$sub"
  gsutil -m rsync -r "gs://sen1floods11/v1.1/$sub" "$DEST/sen1floods11/v1.1/$sub"
done

# S1S2-Water. The md5 sums are the ones Zenodo publishes for the record (https://zenodo.org/api/records/11278238, read 2026-11-13)
mkdir -p "$DEST/s1s2_water"
declare -A MD5=([1]=8b40e4281944faf55d8438996796d373 [2]=8803693121ab03aa30e1e6cb4bf7a51d [3]=cdf974388e66c44652dc1d91f5bfa203
                [4]=e004d93785157f1585b8b114495d3344 [5]=a969bb1d8446fa96d10c42b4a63706b4 [6]=b462543bfcac14f5fc788fa4a6d4cce1)
for n in 1 2 3 4 5 6; do
  get_zip "https://zenodo.org/records/11278238/files/part$n.zip" "$DEST/s1s2_water" "${MD5[$n]}"
done

echo "Done"
