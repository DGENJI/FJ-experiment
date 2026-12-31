#!/usr/bin/env bash
# Fetch the base vectors of one dataset into data/vectors/ and verify them
# byte-for-byte (md5) against the files the experiments were designed on.
#   scripts/get_data.sh 1|2|3|4|5|6|7|8|9|10|11|12|13|14, or <n>s (10k x 1M version of <n>)
# Sources (all verified to reproduce the exact bytes):
#   SIFT, GIST  texmex corpus  ftp://ftp.irisa.fr/local/texmex/corpus/{sift,gist}.tar.gz
#   GloVe       http://downloads.cs.stanford.edu/nlp/data/glove.twitter.27B.zip
#               (200-d file, converted to fvecs)
#   GloVe angular (7)  the GloVe file above with every vector scaled to unit length
#               (scripts/normalize_fvecs.py; deterministic, md5-checked); reuses
#               data/vectors/glove1.2m_base.fvecs of dataset 3 when it is there; 12 shares the file
#   SIFT uniform (8)   the SIFT file above (shared with dataset 1)
#   GloVe 10k probes (13, 14)  Y = the GloVe file of dataset 3 (13) or 7 (14); X = its rows
#               listed in data/attr/glove_sub_rows.ivecs (scripts/take_rows.py), md5-checked
#   <n>s        Y = dataset <n>'s file(s); X = 10,000 rows of <n>'s X (DS_ROWS, scripts/take_rows.py),
#               md5-checked
#   DEEP        the first 2,000,000 rows of Yandex DEEP10M (96-d, unit norm), fetched with an
#               HTTP range request (768 MB of the 3.8 GB file), split into X = rows 0 .. 999,999
#               and Y = rows 1,000,000 .. 1,999,999, each converted to fvecs:
#               https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.10M.fbin
#   YFCC        the first 2,000,000 rows of Big-ANN YFCC-10M (192-d uint8), fetched with an HTTP
#               range request (384 MB of the 1.9 GB file), split into X and Y like DEEP and
#               converted to float32 fvecs (datasets 5 and 6 share the files):
#               https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/base.10M.u8bin
#   T2I (11)    the first 2,000,000 rows of Yandex Text-to-Image-1B base.10M.fbin (200-d,
#               inner product), HTTP range request (1.6 GB), md5-checked, then converted by
#               scripts/t2i_to_fvecs.py (X: unit length + 0; Y: + sqrt(M^2 - |y|^2), so that
#               squared L2 ranks exactly like inner product):
#               https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.10M.fbin
# If you already have the file, point DATA_SRC at the directory holding it
# (local path, or user@host:/path for rsync) and nothing is downloaded.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/datasets.sh
ds_select "$1"
mkdir -p data/vectors
OUT=data/vectors/$DS_FILE
check() { [ "$(md5sum "$1" | cut -d' ' -f1)" = "$2" ]; }

while read -r _ attr md5 _ yattr ymd5 _; do
  check "$attr" "$md5" || { echo "$attr: md5 mismatch"; exit 1; }
  [ -z "${yattr:-}" ] || check "$yattr" "$ymd5" || { echo "$yattr: md5 mismatch"; exit 1; }
done < <(ds_labels)
YOUT=${DS_YFILE:+data/vectors/$DS_YFILE}
if [ -f "$OUT" ] && check "$OUT" "$DS_MD5" && { [ -z "$YOUT" ] || { [ -f "$YOUT" ] && check "$YOUT" "$DS_YMD5"; }; }; then
  echo "$OUT${YOUT:+ and $YOUT} present, md5 OK"; exit 0; fi

PY=${PY:-python3}
if [ -n "$DS_SUB" ]; then    # 10k x 1M: the full dataset, then X = 10,000 rows of its X
  scripts/get_data.sh "$DS_ORIG"
  $PY scripts/take_rows.py "data/vectors/$DS_XSRC" "$DS_ROWS" "$OUT"
  check "$OUT" "$DS_MD5" || { echo "$OUT: md5 MISMATCH (expected $DS_MD5)"; exit 1; }
  echo "$OUT: md5 OK"; exit 0
fi
if [ "$DS" = glove_angular ] || [ "$DS" = glove_ang_vb ]; then    # derived file: get the raw GloVe (dataset 3), then normalize it
  scripts/get_data.sh 3
  echo "normalizing data/vectors/glove1.2m_base.fvecs to unit length"
  $PY scripts/normalize_fvecs.py data/vectors/glove1.2m_base.fvecs "$OUT"
  check "$OUT" "$DS_MD5" || { echo "$OUT: md5 MISMATCH (expected $DS_MD5)"; exit 1; }
  echo "$OUT: md5 OK"; exit 0
fi
if [ "$DS" = glove_sub ] || [ "$DS" = glove_ang_sub ]; then   # X = 10,000 rows of the GloVe file Y
  if [ "$DS" = glove_sub ]; then scripts/get_data.sh 3; else scripts/get_data.sh 7; fi
  $PY scripts/take_rows.py "$YOUT" data/attr/glove_sub_rows.ivecs "$OUT"
  check "$OUT" "$DS_MD5" || { echo "$OUT: md5 MISMATCH (expected $DS_MD5)"; exit 1; }
  echo "$OUT: md5 OK"; exit 0
fi
TMP=data/vectors/tmp_$DS; mkdir -p "$TMP"
if [ -n "${DATA_SRC:-}" ]; then
  for f in $DS_FILE $DS_YFILE; do
    echo "copying $f from $DATA_SRC"
    if [[ "$DATA_SRC" == *:* ]]; then rsync -a --progress "$DATA_SRC/$f" "data/vectors/$f"; else cp "$DATA_SRC/$f" "data/vectors/$f"; fi
  done
else
  case $DS in
    sift|gist|sift_uniform)
      SRC=${DS%_uniform}
      URL=ftp://ftp.irisa.fr/local/texmex/corpus/$SRC.tar.gz
      echo "downloading $URL"
      curl -fL --retry 5 -C - --progress-bar -o "$TMP/$SRC.tar.gz" "$URL"
      tar xzf "$TMP/$SRC.tar.gz" -C "$TMP" "$SRC/$DS_FILE"
      mv "$TMP/$SRC/$DS_FILE" "$OUT" ;;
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
    t2i)
      # header (8 bytes) + 2,000,000 x 200 float32; md5-checked before use
      PART_MD5=7e9f2bfb28b532b969ab7d04f50fe1a4
      URL=https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.10M.fbin
      if [ -f "$TMP/t2i2m.fbin" ] && check "$TMP/t2i2m.fbin" $PART_MD5; then echo "t2i2m.fbin: already downloaded"
      else echo "downloading the first 2M rows of $URL (1.6 GB)"
        curl -fL --retry 5 --progress-bar -r 0-1600000007 -o "$TMP/t2i2m.fbin" "$URL"; fi
      check "$TMP/t2i2m.fbin" $PART_MD5 || { echo "t2i2m.fbin: md5 MISMATCH (expected $PART_MD5), deleted; run again"; rm -f "$TMP/t2i2m.fbin"; exit 1; }
      echo "t2i2m.fbin: md5 OK, converting (inner product -> squared L2)"
      $PY scripts/t2i_to_fvecs.py "$TMP/t2i2m.fbin" "$OUT" "$YOUT" 1000000 ;;
    yfcc_*)
      # header (8 bytes) + 2,000,000 x 192 uint8; md5-checked before use
      PART_MD5=e2cc256c03563b769ea4d712f41864ad
      URL=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/base.10M.u8bin
      if [ -f "$TMP/yfcc2m.u8bin" ] && check "$TMP/yfcc2m.u8bin" $PART_MD5; then echo "yfcc2m.u8bin: already downloaded"
      else echo "downloading the first 2M rows of $URL (384 MB)"
        curl -fL --retry 5 --progress-bar -r 0-384000007 -o "$TMP/yfcc2m.u8bin" "$URL"; fi
      check "$TMP/yfcc2m.u8bin" $PART_MD5 || { echo "yfcc2m.u8bin: md5 MISMATCH (expected $PART_MD5), deleted; run again"; rm -f "$TMP/yfcc2m.u8bin"; exit 1; }
      echo "yfcc2m.u8bin: md5 OK, converting"
      $PY scripts/fbin_to_fvecs.py "$TMP/yfcc2m.u8bin" "$OUT" 0 1000000
      $PY scripts/fbin_to_fvecs.py "$TMP/yfcc2m.u8bin" "$YOUT" 1000000 1000000 ;;
  esac
fi
check "$OUT" "$DS_MD5" || { echo "$OUT: md5 MISMATCH (expected $DS_MD5)"; exit 1; }
[ -z "$YOUT" ] || check "$YOUT" "$DS_YMD5" || { echo "$YOUT: md5 MISMATCH (expected $DS_YMD5)"; exit 1; }
echo "$OUT${YOUT:+ and $YOUT}: md5 OK"; rm -rf "$TMP"
