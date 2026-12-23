#!/usr/bin/env bash
source src/env.sh
bash src/assessplus.sh "$1" 4:4231:train:no_cyc 4:4231:train:no_spectra
bash src/alignfull.sh "$1" 1 full
