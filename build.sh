#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
exec fpc -FuCUDA -FuVulkan -FiVulkan -FUbuild -FE. -B -O3 -CpCOREAVX2 -OpCOREAVX2 pascallm.pas
