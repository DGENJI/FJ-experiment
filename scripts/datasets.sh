# Dataset table, sourced by the other scripts.  ds_select 1|2|3|4|sift|gist|glove|deep
ds_select() {
  case "$1" in
    1|sift)  DS=sift;  DS_FILE=sift_base.fvecs;     DS_N=1000000; DS_D=128; DS_MD5=469e2c5345fa5c655db16305970e0b42 ;;
    2|gist)  DS=gist;  DS_FILE=gist_base.fvecs;     DS_N=1000000; DS_D=960; DS_MD5=b77185fcf47fde607da6343d435165d8 ;;
    3|glove) DS=glove; DS_FILE=glove1.2m_base.fvecs; DS_N=1193514; DS_D=200; DS_MD5=7cca61133aad78c43aa92d9990c16c72 ;;
    4|deep)  DS=deep;  DS_FILE=deep1m_base.fvecs;   DS_N=1000000; DS_D=96;  DS_MD5=c92533883bdb0a52b54272b23806bae5 ;;
    *) echo "unknown dataset '$1' (use 1 = SIFT, 2 = GIST, 3 = GloVe, 4 = DEEP1M)" >&2; return 1 ;;
  esac
  DS_ATTR_MD5=$(case $DS in sift|gist|deep) echo 0f39ce834c42cb112e582a40b4df8a46;; glove) echo 1c2b222394124fcc560f7610999c2cf0;; esac)
}
