#!/bin/bash
set -eu
cd "$(dirname "$0")"
test "$(uname -sm)" = "Darwin arm64" || { echo 'Нужен Mac на Apple Silicon'; exit 1; }
mkdir -p engine
asset='sd-master-da1c031-bin-Darwin-macOS-26.7.2-arm64.zip'
expected='994f41af5a98e65dd6229b866ee16a12e11e38e3e5c31cf8deed858b823a9a5d'
if [ ! -f engine/metal.zip ]; then
  curl -fL --retry 2 --proto '=https' --proto-redir '=https' -o engine/metal.zip.part \
    "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1203-da1c031/$asset"
  echo "$expected  engine/metal.zip.part" | shasum -a 256 -c -
  mv engine/metal.zip.part engine/metal.zip
fi
echo "$expected  engine/metal.zip" | shasum -a 256 -c -
unzip -oq engine/metal.zip sd-cli libstable-diffusion.dylib -d engine
chmod u+x engine/sd-cli
engine/sd-cli --version
