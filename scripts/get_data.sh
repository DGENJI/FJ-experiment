#!/usr/bin/env bash
# Fetch the base vectors of one dataset into data/vectors/ and verify them
# byte-for-byte (md5) against the files the experiments were designed on.
#   scripts/get_data.sh 1|2|3|4
# Sources (all verified to reproduce the exact bytes):
#   SIFT, GIST  texmex corpus  ftp://ftp.irisa.fr/local/texmex/corpus/{sift,gist}.tar.gz
#   GloVe       http://downloads.cs.stanford.edu/nlp/data/glove.twitter.27B.zip
#               (200-d file, converted to fvecs)
#   DEEP        the first 2,000,000 rows of Yandex DEEP10M (96-d, unit norm), fetched with an
#               HTTP range request (768 MB of the 3.8 GB file), split into X = rows 0 .. 999,999
#               and Y = rows 1,000,000 .. 1,999,999, each converted to fvecs:
#               https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.10M.fbin
# If you already have the file, point DATA_SRC at the directory holding it
# (local path, or user@host:/path for rsync) and nothing is downloaded.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/datasets.sh
ds_select "$1"
mkdir -p data/vectors
OUT=data/vectors/$DS_FILE
check() { [ "$(md5sum "$1" | cut -d' ' -f1)" = "$2" ]; }

while read -r _ attr md5 _ yattr ymd5; do
  check "$attr" "$md5" || { echo "$attr: md5 mismatch"; exit 1; }
  [ -z "${yattr:-}" ] || check "$yattr" "$ymd5" || { echo "$yattr: md5 mismatch"; exit 1; }
done < <(ds_labels)
YOUT=${DS_YFILE:+data/vectors/$DS_YFILE}
if [ -f "$OUT" ] && check "$OUT" "$DS_MD5" && { [ -z "$YOUT" ] || { [ -f "$YOUT" ] && check "$YOUT" "$DS_YMD5"; }; }; then
  echo "$OUT${YOUT:+ and $YOUT} present, md5 OK"; exit 0; fi

PY=${PY:-python3}
TMP=data/vectors/tmp_$DS; mkdir -p "$TMP"
if [ -n "${DATA_SRC:-}" ]; then
  for f in $DS_FILE $DS_YFILE; do
    echo "copying $f from $DATA_SRC"
    if [[ "$DATA_SRC" == *:* ]]; then rsync -a --progress "$DATA_SRC/$f" "data/vectors/$f"; else cp "$DATA_SRC/$f" "data/vectors/$f"; fi
  done
else
  case $DS in
    sift|gist)
      URL=ftp://ftp.irisa.fr/local/texmex/corpus/$DS.tar.gz
      echo "downloading $URL"
      curl -fL --retry 5 -C - --progress-bar -o "$TMP/$DS.tar.gz" "$URL"
      tar xzf "$TMP/$DS.tar.gz" -C "$TMP" "$DS/$DS_FILE"
      mv "$TMP/$DS/$DS_FILE" "$OUT" ;;
    glove)
      # plain HTTP (like the FTP sources above): no TLS certificate store needed.
      # The zip is md5-checked before use, so integrity does not rest on TLS.
      ZIP_MD5=2d4ef08e896a46cd1bacedd0be5d0e75
      URL=http://downloads.cs.stanford.edu/nlp/data/glove.twitter.27B.zip
      if [ -f "$TMP/glove.zip" ] && check "$TMP/glove.zip" $ZIP_MD5; then echo "glove.zip: already downloaded"
      else echo "downloading $URL"; curl -fL --retry 5 -C - --progress-bar -o "$TMP/glove.zip" "$URL"; fi
      check "$TMP/glove.zip" $ZIP_MD5 || { echo "glove.zip: md5 MISMATCH (expected $ZIP_MD5), deleted; run again"; rm -f "$TMP/glove.zip"; exit 1; }
      echo "glove.zip: md5 OK, converting"
      # unpacked with Python's zipfile: some servers have no unzip
      $PY -c 'import shutil, sys, zipfile
shutil.copyfileobj(zipfile.ZipFile(sys.argv[1]).open(sys.argv[2]), sys.stdout.buffer, 1 << 20)' \
        "$TMP/glove.zip" glove.twitter.27B.200d.txt | $PY scripts/glove_to_fvecs.py "$OUT" ;;
    deep)
      # header (8 bytes) + 2,000,000 x 96 float32; md5-checked before use
      PART_MD5=de06aa0e8506d696b07eb6d5fa943e0d
      URL=https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.10M.fbin
      if [ -f "$TMP/deep2m.fbin" ] && check "$TMP/deep2m.fbin" $PART_MD5; then echo "deep2m.fbin: already downloaded"
      else echo "downloading the first 2M rows of $URL (768 MB)"
        curl -fL --retry 5 --progress-bar -r 0-768000007 -o "$TMP/deep2m.fbin" "$URL"; fi
      check "$TMP/deep2m.fbin" $PART_MD5 || { echo "deep2m.fbin: md5 MISMATCH (expected $PART_MD5), deleted; run again"; rm -f "$TMP/deep2m.fbin"; exit 1; }
      echo "deep2m.fbin: md5 OK, converting"
      $PY scripts/fbin_to_fvecs.py "$TMP/deep2m.fbin" "$OUT" 0 1000000
      $PY scripts/fbin_to_fvecs.py "$TMP/deep2m.fbin" "$YOUT" 1000000 1000000 ;;
  esac
fi
check "$OUT" "$DS_MD5" || { echo "$OUT: md5 MISMATCH (expected $DS_MD5)"; exit 1; }
[ -z "$YOUT" ] || check "$YOUT" "$DS_YMD5" || { echo "$YOUT: md5 MISMATCH (expected $DS_YMD5)"; exit 1; }
echo "$OUT${YOUT:+ and $YOUT}: md5 OK"; rm -rf "$TMP"
