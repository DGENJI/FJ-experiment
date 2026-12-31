# Dataset table, sourced by the other scripts.  ds_select 1|2|3|4|5|6|7|8|9|10|11|12|12a|12b|13|14|sift|gist|glove|deep|yfcc_lt|yfcc_gt|glove_angular|sift_uniform|deep_c20|yfcc_near|t2i|glove_ang_vb|glove_sub|glove_ang_sub, and <n>s (the 10k x 1M version of <n>, below)
#   1-3: self-joins (X = Y). 4: DEEP, a two-set join X ⋈ Y of two disjoint 1M slices of
#   DEEP10M (X = rows 0 .. 999,999, Y = rows 1,000,000 .. 1,999,999).
#   5, 6: YFCC X ⋈ Y (rows 0 .. 999,999 and 1,000,000 .. 1,999,999 of Big-ANN YFCC-10M, 192-d)
#   with a NUMERIC attribute a (VecBench's range column); join condition 5: a(x) < a(y),
#   6: a(x) > a(y). DS_FILTER / DS_SIMC: the filter and the similarity widths c.
#   7: GloVe1.2M ANGULAR self-join: every vector scaled to unit length (squared L2 on unit
#   vectors ranks like cosine), uniform labels C = 5, 10, 20 (the local GloVe1.2M study's).
#   8: SIFT1M self-join with the local SIFT1M study's uniform labels C = 5, 10, 20.
#   7 and 8 use the local study's grid exactly, incl. VBASE at k = 100 over all five ef (DS_VBK100).
#   9: DEEP's C = 20 label set only (dataset 4 = C = 5, 10, 20; C = 15 was its earlier third set).
#   10: YFCC X ⋈ Y with the filter |a(y) - a(x)| < c, c = 0.3 and 0.5 (filter near<c>; the trees
#   use the same c as "similar"), one complete experiment per c.
#   11: Text-to-Image (T2I) X ⋈ Y, inner product reduced exactly to squared L2
#   (scripts/t2i_to_fvecs.py), 2 x 1M x 200 (+1), uniform labels C = 5, 10, 20.
#   12: GloVe1.2M ANGULAR (dataset 7's unit-length vectors) with VecBench's labels (dataset 3's
#   column), self-join: the baselines and FJoin (all-results seeds), split over two servers:
#   12a = VBASE (both term_cond) + SimJoin (the longest searches), 12b = the rest; 12 = both.
#   The ablation and FJoin with top-result seeds on these data: ./run.sh a2.
#   13: GloVe two-set join X ⋈ Y with X = 10,000 rows of GloVe1.2M (data/attr/glove_sub_rows.ivecs:
#   sampled uniformly without replacement, seed 12345) and Y = all of GloVe1.2M, raw vectors
#   (L2), VecBench's labels (X keeps its rows' labels). Exactly the 10k-probe subset of the
#   earlier exploration study where the attribute-aware MST gained (X ⊂ Y: a probe's own row
#   is in Y and counts, in the ground truth and in the search). 14: the same rows and labels
#   on GloVe angular (dataset 7's unit-length vectors). Both run every method of the paper
#   plus the ablation cells, with one more ef at k = 100 (1000).
#   <n>s (e.g. 8s): the 10k x 1M version of dataset <n>, a two-set join X ⋈ Y with X = 10,000 rows
#   of <n>'s X (data/attr/rows10k_1m.ivecs: sampled uniformly without replacement, seed 12345,
#   sorted; GloVe: glove_sub_rows.ivecs, the rows of 13 / 14) and Y = <n>'s Y (self-joins: all
#   of <n>'s vectors, so X ⊂ Y and a probe's own row counts, as in 13 / 14). X keeps its rows'
#   labels (data/attr/sub10k/, scripts/take_labels.py; md5s in data/attr/sub10k/md5.txt).
#   Name <n>'s dataset + "_10k" (results/sift_uniform_10k/C10, CSV name sift_C10_10k).
#   DS_ONLY: restrict the label sets to one subfolder (9: C20; env ONLY overrides it).
#   DS_METHODS: the dataset's methods. DS_NY: rows of Y when it differs from X. DS_EFS100: ef at k = 100.
ds_select() {
  if [[ $1 =~ ^[0-9]+s$ ]]; then ds_select_base "${1%s}" || return 1; ds_sub10k
  elif [[ $1 == *_10k ]]; then ds_select_base "${1%_10k}" || return 1; ds_sub10k; else DS_SUB=""; DS_ORIG=""; DS_ROWS=""; DS_XSRC=""; ds_select_base "$1"; fi
}
ds_sub10k() {   # the selected dataset -> its 10k x 1M version
  DS_SUB=1; DS_ORIG=$DS
  [ -n "$DS_YFILE" ] || { DS_YFILE=$DS_FILE; DS_YMD5=$DS_MD5; }      # self-join: Y = all of its vectors
  DS_NY=$DS_N
  case $DS_N in 1193514) DS_ROWS=data/attr/glove_sub_rows.ivecs ;; *) DS_ROWS=data/attr/rows10k_1m.ivecs ;; esac
  DS_XSRC=$DS_FILE; DS_FILE=${DS_FILE%.fvecs}_10k.fvecs; DS_N=10000
  case $DS_XSRC in
    sift_base.fvecs) DS_MD5=1967c86d09b3b65a4c54004439741db4 ;;
    gist_base.fvecs) DS_MD5=61a4520917221f40df75fd9838369946 ;;
    glove1.2m_angular_base.fvecs) DS_MD5=bab9e991977bf6df2e771d83be7b5c78 ;;
    deep_x.fvecs) DS_MD5=7dc1765c4da1fb205d1a332eef415999 ;;
    t2i_x.fvecs) DS_MD5=655992c6130a19f3dd5d3da93541a6c7 ;;
    yfcc_x.fvecs) DS_MD5=aeaacd47b4dee8850a59ba99ff3a45d9 ;;
    *) echo "dataset $DS has no 10k x 1M version" >&2; return 1 ;;
  esac
  DS=${DS}_10k
}
ds_select_base() {
  DS_YFILE=""; DS_YMD5=""; DS_FILTER=eq; DS_SIMC=""; DS_VBK100=""; DS_ONLY=""; DS_METHODS=""; DS_NY=""; DS_EFS100=""
  case "$1" in
    1|sift)  DS=sift;  DS_FILE=sift_base.fvecs;     DS_N=1000000; DS_D=128; DS_MD5=469e2c5345fa5c655db16305970e0b42 ;;
    2|gist)  DS=gist;  DS_FILE=gist_base.fvecs;     DS_N=1000000; DS_D=960; DS_MD5=b77185fcf47fde607da6343d435165d8 ;;
    3|glove) DS=glove; DS_FILE=glove1.2m_base.fvecs; DS_N=1193514; DS_D=200; DS_MD5=7cca61133aad78c43aa92d9990c16c72 ;;
    4|deep|9|deep_c20)
             case $1 in 9|deep_c20) DS_ONLY=C20 ;; esac
             DS=deep;  DS_FILE=deep_x.fvecs;        DS_N=1000000; DS_D=96;  DS_MD5=c92533883bdb0a52b54272b23806bae5
             DS_YFILE=deep_y.fvecs; DS_YMD5=d142e551372088030eec0c4611273e1b ;;
    5|yfcc_lt|6|yfcc_gt)
             case $1 in 5|yfcc_lt) DS=yfcc_lt; DS_FILTER=lt ;; *) DS=yfcc_gt; DS_FILTER=gt ;; esac
             DS_FILE=yfcc_x.fvecs; DS_N=1000000; DS_D=192; DS_MD5=88dba620d0da7926b00bb9d52c225da4
             DS_YFILE=yfcc_y.fvecs; DS_YMD5=80036c5b694ebab33f43e352b97ed668; DS_SIMC=0.1,0.2 ;;
    7|glove_angular) DS=glove_angular; DS_FILE=glove1.2m_angular_base.fvecs; DS_N=1193514; DS_D=200
             DS_MD5=10965b0404f91c005d1129a7303c0602; DS_VBK100=100,150,200,300,500 ;;
    12|glove_ang_vb|12a|12b) DS=glove_ang_vb; DS_FILE=glove1.2m_angular_base.fvecs; DS_N=1193514; DS_D=200
             DS_MD5=10965b0404f91c005d1129a7303c0602
             case $1 in 12a) DS_METHODS=vbase,vbase_tc1,nsg_simjoin_post ;; 12b) DS_METHODS=nsg_post,nsg_reuse,hnsw_post,faiss_acorn1,hnsw_reuse ;; *) DS_METHODS=vbase,vbase_tc1,nsg_simjoin_post,nsg_post,nsg_reuse,hnsw_post,faiss_acorn1,hnsw_reuse ;; esac ;;
    8|sift_uniform)  DS=sift_uniform; DS_FILE=sift_base.fvecs; DS_N=1000000; DS_D=128
             DS_MD5=469e2c5345fa5c655db16305970e0b42; DS_VBK100=100,150,200,300,500 ;;
    10|yfcc_near)
             DS=yfcc_near; DS_FILTER=near0.3,near0.5
             DS_FILE=yfcc_x.fvecs; DS_N=1000000; DS_D=192; DS_MD5=88dba620d0da7926b00bb9d52c225da4
             DS_YFILE=yfcc_y.fvecs; DS_YMD5=80036c5b694ebab33f43e352b97ed668 ;;
    11|t2i)  DS=t2i; DS_FILE=t2i_x.fvecs; DS_N=1000000; DS_D=201; DS_MD5=6a0e62b84c87c500a83a7c1afdb22ac6
             DS_YFILE=t2i_y.fvecs; DS_YMD5=c3154559ada0f3ca16367e74d2b2c7c5 ;;
    13|glove_sub|14|glove_ang_sub)
             case $1 in
               13|glove_sub) DS=glove_sub; DS_MD5=f392a0e71a93d1897ef6f19269b67f78
                             DS_YFILE=glove1.2m_base.fvecs; DS_YMD5=7cca61133aad78c43aa92d9990c16c72 ;;
               *)            DS=glove_ang_sub; DS_MD5=bab9e991977bf6df2e771d83be7b5c78
                             DS_YFILE=glove1.2m_angular_base.fvecs; DS_YMD5=10965b0404f91c005d1129a7303c0602 ;;
             esac
             DS_FILE=${DS}_x.fvecs; DS_N=10000; DS_NY=1193514; DS_D=200; DS_EFS100=100,150,200,300,500,1000
             DS_METHODS=vbase,vbase_tc1,faiss_acorn1,hnsw_reuse,nsg_reuse,nsg_simjoin_post,nsg_post,hnsw_post,hnsw_kruskal_parent,hnsw_phi_parent,hnsw_kruskal_multi,nsg_kruskal_parent,nsg_phi_parent,nsg_kruskal_multi ;;
    *) echo "unknown dataset '$1' (use 1 = SIFT, 2 = GIST, 3 = GloVe, 4 = DEEP X ⋈ Y, 5 / 6 = YFCC X ⋈ Y with a(x) < a(y) / a(x) > a(y), 7 = GloVe angular, 8 = SIFT uniform labels, 9 = DEEP C = 20 only, 10 = YFCC |a(y) - a(x)| < c, 11 = T2I X ⋈ Y, 12 = GloVe angular with VecBench labels (12a, 12b: its two halves), 13 / 14 = GloVe 10k probes ⋈ GloVe1.2M, raw / angular)" >&2; return 1 ;;
  esac
}
# The label sets of the selected dataset, one line each: NAME ATTR MD5 SUB [YATTR YMD5 [FILTER]]
#   NAME  dataset name in the CSV;  ATTR  label file (of X);  SUB  subfolder of results/<ds> and
#   work/<ds> ("." = none);  YATTR  label file of Y (two-set join only);  FILTER  this set's
#   filter, when it differs per set (10: near0.3, near0.5).
#   SIFT, GIST, GloVe, GloVe angular (12): VecBench's column (500 Zipf labels).
#   13, 14: X = the labels of the 10,000 rows (glove_sub_x.ivecs), Y = VecBench's column.
#   DEEP: uniform labels C = 5, 10, 20, drawn separately for X and Y (scripts/gen_labels.py);
#   one complete experiment per C (C = 15: deep_{x,y}_C15, its earlier third set, still in data/attr).
#   T2I: DEEP's label files (labels do not depend on the vectors).
#   GloVe angular (7), SIFT uniform (8): uniform labels C = 5, 10, 20, the exact files of the
#   local study (scripts/gen_labels.py, default seed, N = 1,193,514 / 1,000,000; sift_u_C5/C10
#   are byte-identical to deep_x_C5/C10); one complete self-join experiment per C.
#   YFCC: one numeric value per row (.f32): VecBench's range column (LogNormal(0, 1)),
#   rows 0 .. 999,999 for X and 1,000,000 .. 1,999,999 for Y. The c values are not label
#   sets: every c runs in the same experiment (methods hnsw_reuse_c<c>, nsg_reuse_c<c>).
ds_labels() {
  ds_labels_all | while read -r l; do
    [ -z "$DS_ONLY" ] || [ "$(echo "$l" | cut -d' ' -f4)" = "$DS_ONLY" ] || continue
    if [ -z "$DS_SUB" ]; then echo "$l"; continue; fi
    read -r name attr md5 sub yattr ymd5 filt <<< "$l"       # 10k x 1M: X = the rows' labels
    [ -n "$yattr" ] || { yattr=$attr; ymd5=$md5; }
    sa=data/attr/sub10k/$(basename "$attr")
    echo "${name}_10k $sa $(awk -v f="sub10k/$(basename "$attr")" '$2 == f {print $1}' data/attr/sub10k/md5.txt) $sub $yattr $ymd5${filt:+ $filt}"
  done
}
ds_labels_all() {
  local DS=${DS_ORIG:-$DS}
  case $DS in
    sift|gist) echo "$DS data/attr/$DS.ivecs 0f39ce834c42cb112e582a40b4df8a46 ." ;;
    glove)     echo "glove data/attr/glove.ivecs 1c2b222394124fcc560f7610999c2cf0 ." ;;
    glove_ang_vb) echo "glove_ang_vb data/attr/glove.ivecs 1c2b222394124fcc560f7610999c2cf0 ." ;;
    glove_sub|glove_ang_sub) echo "$DS data/attr/glove_sub_x.ivecs 5283d6ded6f86c261f312ac2a532d451 . data/attr/glove.ivecs 1c2b222394124fcc560f7610999c2cf0" ;;
    deep|t2i)  echo "${DS}_C5 data/attr/deep_x_C5.ivecs 3f4ed46c34b7613c77f9f65bfab60cd8 C5 data/attr/deep_y_C5.ivecs 15ee38761e7995e9a54e30e3f2aba25f"
               echo "${DS}_C10 data/attr/deep_x_C10.ivecs 48b12b535485539c6b9d826cab39b806 C10 data/attr/deep_y_C10.ivecs 4d2b3d6339de0f2b893386dffa1c4bef"
               echo "${DS}_C20 data/attr/deep_x_C20.ivecs f51d7e050db72c8303d8bc6feb785dc2 C20 data/attr/deep_y_C20.ivecs c7844853aa59478743e735eb67a67644" ;;
    yfcc_near) for c in 0.3 0.5; do
                 echo "yfcc_near_c$c data/attr/yfcc_x_range.f32 27eb677b881701ef4af6794e973df90f c$c data/attr/yfcc_y_range.f32 0a2b116b071f214c3b10c414de0a0986 near$c"
               done ;;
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
