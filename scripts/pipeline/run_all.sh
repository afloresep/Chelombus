#!/usr/bin/env bash
# ============================================================================
#  Train, assign and build a static atlas with all secondary maps.
#  For existing assignments use chelombus build-atlas labels/ atlas/ directly.
# ----------------------------------------------------------------------------
set -uo pipefail

# --- Which python to use for each half (edit these two paths if needed) ------
PQ=/home/afloresep/miniforge3/envs/pqkmeans/bin/python   # compute / GPU
TM=/home/afloresep/miniforge3/envs/tmap2/bin/python       # tmap2 viz

# --- Where the code lives ----------------------------------------------------
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)   # this checkout
P=$REPO/scripts/pipeline   # all pipeline scripts (01..06 + helpers) live here

# --- Your data and where results go (EDIT THESE) -----------------------------
SRC=/mnt/10tb_hdd/cleaned_enamine_10b/output_file_0.cxsmiles  # input file(s)
ROOT=/mnt/10tb_hdd/enamine_1b                                  # all output here
SMILES_COL=1     # 0-based column that holds the SMILES in $SRC
ID_COL=0         # 0-based column that holds the molecule id, or empty (see note below)
K=50000          # number of clusters
TRAIN_SAMPLE=100000000   # molecules used to TRAIN (you don't need all 1B)

#
# NOTE on columns: if your file is just ONE SMILES per line with nothing else,
# set SMILES_COL=0 and ID_COL= (empty); the molecules will then be
# auto-numbered (0,1,2,...). Set ID_COL only when your file really has an id
# column you want to keep.
# ----------------------------------------------------------------------------

SAMPLE=$ROOT/train_sample.smi
mkdir -p "$ROOT"
say(){ echo "[$(date '+%F %T')] === $* ==="; }
die(){ echo "[$(date '+%F %T')] !!! FAILED: $* - stopping." >&2; exit 1; }

# ── STEP 1: TRAIN the models on a sample (GPU) ───────────────────────────────
# 01_train_models.py samples MQN fingerprints, trains the PQ encoder, then trains
# the K=$K clusterer, writing $ROOT/models/{encoder,clusterer}.joblib.
# (As its last internal stage it also assigns the *sample*; we ignore that -
#  the real assignment of all 1B molecules is STEP 2.)
if [ ! -f "$ROOT/models/clusterer.joblib" ]; then
  if [ ! -f "$SAMPLE" ]; then
    say "STEP 1a: taking a ${TRAIN_SAMPLE}-line training sample from $SRC"
    head -n "$TRAIN_SAMPLE" "$SRC" > "$SAMPLE" || die "sample"
  fi
  say "STEP 1b: training encoder + clusterer (K=$K) on the sample"
  "$PQ" "$P/01_train_models.py" --input "$SAMPLE" --output "$ROOT" \
        --n-clusters "$K" --smiles-col "$SMILES_COL" --resume || die "train"
else
  say "STEP 1: models already trained, skipping"
fi
say "MODELS READY: $ROOT/models/{encoder,clusterer}.joblib"

# ── STEP 2: ASSIGN a cluster to every molecule (full ~1B GPU pass) ───────────
# Resumable: each output chunk that already exists is skipped on re-run.
say "STEP 2: assigning all molecules to clusters (full pass, --resume)"
"$PQ" "$P/02_assign_clusters.py" --input "$SRC" --output "$ROOT/labels" \
      --encoder "$ROOT/models/encoder.joblib" \
      --clusterer "$ROOT/models/clusterer.joblib" \
      --smiles-col "$SMILES_COL" ${ID_COL:+--id-col "$ID_COL"} \
      --device gpu --resume || die "assign"

# Grouping, representatives and both map levels share the CLI's checkpoints.
cd "$REPO" || die "checkout"
say "STEP 3: building the complete static TMAP2 atlas"
"$TM" -m chelombus._atlas.cli build-atlas "$ROOT/labels" "$ROOT/atlas" || die "atlas"
say "READY. Publish $ROOT/atlas/ or serve locally:"
printf '%q -m http.server 8863 --bind 127.0.0.1 --directory %q\n' "$TM" "$ROOT/atlas"
