#!/bin/bash
# Character assets: MakeHuman / MPFB (exported characters and renders are CC0). Not stored in this repository.
set -e
cd "$(dirname "$0")/.."; mkdir -p build/dl; cd build/dl
[ -d mpfb2 ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/makehumancommunity/mpfb2
[ -f mh.deb ] || curl -fL -o mh.deb http://archive.ubuntu.com/ubuntu/pool/universe/m/makehuman/makehuman-data_1.1.1-1_all.deb
[ -d mh ] || dpkg-deb -x mh.deb mh
ln -sfn "$PWD/mpfb2/src/mpfb/data" ../mpfb_data
ln -sfn "$PWD/mh/usr/share/makehuman/data" ../mh_data
