# Dataset table, sourced by the other scripts.  ds_select 1|2|3|4|5|6|7|8|sift|gist|glove|deep|yfcc_lt|yfcc_gt|glove_angular|sift_uniform
#   1-3: self-joins (X = Y). 4: DEEP, a two-set join X ⋈ Y of two disjoint 1M slices of
#   DEEP10M (X = rows 0 .. 999,999, Y = rows 1,000,000 .. 1,999,999).
#   5, 6: YFCC X ⋈ Y (rows 0 .. 999,999 and 1,000,000 .. 1,999,999 of Big-ANN YFCC-10M, 192-d)
#   with a NUMERIC attribute a (VecBench's range column); join condition 5: a(x) < a(y),
#   6: a(x) > a(y). DS_FILTER / DS_SIMC: the filter and the similarity widths c.
#   7: GloVe1.2M ANGULAR self-join: every vector scaled to unit length (squared L2 on unit
#   vectors ranks like cosine), uniform labels C = 5, 10, 20 (the local GloVe1.2M study's).
#   8: SIFT1M self-join with the local SIFT1M study's uniform labels C = 5, 10, 20.
#   7 and 8 use the local study's grid exactly, incl. VBASE at k = 100 over all five ef (DS_VBK100).
ds_select() {
  DS_YFILE=""; DS_YMD5=""; DS_FILTER=eq; DS_SIMC=""; DS_VBK100=""
  case "$1" in
    1|sift)  DS=sift;  DS_FILE=sift_base.fvecs;     DS_N=1000000; DS_D=128; DS_MD5=469e2c5345fa5c655db16305970e0b42 ;;
    2|gist)  DS=gist;  DS_FILE=gist_base.fvecs;     DS_N=1000000; DS_D=960; DS_MD5=b77185fcf47fde607da6343d435165d8 ;;
    3|glove) DS=glove; DS_FILE=glove1.2m_base.fvecs; DS_N=1193514; DS_D=200; DS_MD5=7cca61133aad78c43aa92d9990c16c72 ;;
    4|deep)  DS=deep;  DS_FILE=deep_x.fvecs;        DS_N=1000000; DS_D=96;  DS_MD5=c92533883bdb0a52b54272b23806bae5
             DS_YFILE=deep_y.fvecs; DS_YMD5=d142e551372088030eec0c4611273e1b ;;
    5|yfcc_lt|6|yfcc_gt)
             case $1 in 5|yfcc_lt) DS=yfcc_lt; DS_FILTER=lt ;; *) DS=yfcc_gt; DS_FILTER=gt ;; esac
             DS_FILE=yfcc_x.fvecs; DS_N=1000000; DS_D=192; DS_MD5=88dba620d0da7926b00bb9d52c225da4
             DS_YFILE=yfcc_y.fvecs; DS_YMD5=80036c5b694ebab33f43e352b97ed668; DS_SIMC=0.1,0.2 ;;
    7|glove_angular) DS=glove_angular; DS_FILE=glove1.2m_angular_base.fvecs; DS_N=1193514; DS_D=200
             DS_MD5=10965b0404f91c005d1129a7303c0602; DS_VBK100=100,150,200,300,500 ;;
    8|sift_uniform)  DS=sift_uniform; DS_FILE=sift_base.fvecs; DS_N=1000000; DS_D=128
             DS_MD5=469e2c5345fa5c655db16305970e0b42; DS_VBK100=100,150,200,300,500 ;;
    *) echo "unknown dataset '$1' (use 1 = SIFT, 2 = GIST, 3 = GloVe, 4 = DEEP X ⋈ Y, 5 / 6 = YFCC X ⋈ Y with a(x) < a(y) / a(x) > a(y), 7 = GloVe angular, 8 = SIFT uniform labels)" >&2; return 1 ;;
  esac
}
# The label sets of the selected dataset, one line each: NAME ATTR MD5 SUB [YATTR YMD5]
#   NAME  dataset name in the CSV;  ATTR  label file (of X);  SUB  subfolder of results/<ds> and
#   work/<ds> ("." = none);  YATTR  label file of Y (two-set join only).
#   SIFT, GIST, GloVe: VecBench's column (500 Zipf labels).
#   DEEP: uniform labels C = 5, 10, 15, drawn separately for X and Y (scripts/gen_labels.py);
#   one complete experiment per C.
#   GloVe angular (7), SIFT uniform (8): uniform labels C = 5, 10, 20, the exact files of the
#   local study (scripts/gen_labels.py, default seed, N = 1,193,514 / 1,000,000; sift_u_C5/C10
#   are byte-identical to deep_x_C5/C10); one complete self-join experiment per C.
#   YFCC: one numeric value per row (.f32): VecBench's range column (LogNormal(0, 1)),
#   rows 0 .. 999,999 for X and 1,000,000 .. 1,999,999 for Y. The c values are not label
#   sets: every c runs in the same experiment (methods hnsw_reuse_c<c>, nsg_reuse_c<c>).
ds_labels() {
  case $DS in
    sift|gist) echo "$DS data/attr/$DS.ivecs 0f39ce834c42cb112e582a40b4df8a46 ." ;;
    glove)     echo "glove data/attr/glove.ivecs 1c2b222394124fcc560f7610999c2cf0 ." ;;
    deep)      echo "deep_C5 data/attr/deep_x_C5.ivecs 3f4ed46c34b7613c77f9f65bfab60cd8 C5 data/attr/deep_y_C5.ivecs 15ee38761e7995e9a54e30e3f2aba25f"
               echo "deep_C10 data/attr/deep_x_C10.ivecs 48b12b535485539c6b9d826cab39b806 C10 data/attr/deep_y_C10.ivecs 4d2b3d6339de0f2b893386dffa1c4bef"
               echo "deep_C15 data/attr/deep_x_C15.ivecs 6f94d17732aace435c2b9d7e385db72f C15 data/attr/deep_y_C15.ivecs 173779ce8eeabb66c7ad2bc227754827" ;;
    glove_angular)
               echo "glove_ang_C5 data/attr/glove_u_C5.ivecs eb75414943fe2c3d046b31e1e5104039 C5"
               echo "glove_ang_C10 data/attr/glove_u_C10.ivecs 3b6fb291b33460607092211574dfa6db C10"
               echo "glove_ang_C20 data/attr/glove_u_C20.ivecs 6baafd1aca11a2ca52e0de6345392474 C20" ;;
    sift_uniform)
               echo "sift_C5 data/attr/sift_u_C5.ivecs 3f4ed46c34b7613c77f9f65bfab60cd8 C5"
               echo "sift_C10 data/attr/sift_u_C10.ivecs 48b12b535485539c6b9d826cab39b806 C10"
               echo "sift_C20 data/attr/sift_u_C20.ivecs f51d7e050db72c8303d8bc6feb785dc2 C20" ;;
    yfcc_*)    echo "$DS data/attr/yfcc_x_range.f32 27eb677b881701ef4af6794e973df90f . data/attr/yfcc_y_range.f32 0a2b116b071f214c3b10c414de0a0986" ;;
  esac
}
