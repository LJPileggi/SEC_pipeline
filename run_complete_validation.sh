#!/bin/bash
#SBATCH --job-name=val_suite
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:4
#SBATCH -p boost_usr_prod
#SBATCH -A IscrC_BrISkite_0
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --signal=B:TERM@60

VAE_TARGET_EPOCH=${1:-75}
REFINER_TARGET_EPOCH=${2:-25}
SAMPLES_PER_CLASS=${3:-50}
BATCH_SIZE=${4:-16}
CUT_SECS=7
FRACTIONS="1 3 6 12 16 24 32"

PROJECT_DIR="/leonardo_scratch/large/userexternal/$USER/SEC_pipeline"
TEMP_DIR="/leonardo_scratch/large/userexternal/$USER/tmp_val_$SLURM_JOB_ID"
SIF_FILE="$PROJECT_DIR/.containers/clap_pipeline.sif"
CLAP_SCRATCH_WEIGHTS="$PROJECT_DIR/.clap_weights/CLAP_weights_2023.pth"
CLAP_BN0_CONSTANTS="$PROJECT_DIR/.clap_weights/clap_bn0_constants.npz"
ROBERTA_PATH="$PROJECT_DIR/.clap_weights/roberta-base"
DATASEC_GLOBAL="/leonardo_scratch/large/userexternal/$USER/dataSEC"

export VAE_MODELS_GLOBAL="$PROJECT_DIR/.models/vae_model"
export REFINER_MODELS_GLOBAL="$PROJECT_DIR/.models/refiner_model"
export RESULTS_GLOBAL="$PROJECT_DIR/results/validation"

mkdir -p "$TEMP_DIR/dataSEC/RAW_DATASET/raw_wav"
mkdir -p "$TEMP_DIR/work_dir/weights"
mkdir -p "$TEMP_DIR/roberta-base"
mkdir -p "$TEMP_DIR/numba_cache"
mkdir -p "$TEMP_DIR/models/vae_model"
mkdir -p "$TEMP_DIR/models/refiner_model"
mkdir -p "$TEMP_DIR/val_cache"
mkdir -p "$TEMP_DIR/val_cache_mp3"
mkdir -p "$TEMP_DIR/results_validation"
mkdir -p "$RESULTS_GLOBAL"

CLEANED_UP=0

cleanup_job_scratch() {
    local sig=$1
    if [ "$CLEANED_UP" -eq 1 ]; then
        return
    fi
    CLEANED_UP=1

    trap - SIGTERM SIGINT SIGHUP EXIT

    echo -e "\n⚠️ Signal [${sig:-EXIT}] intercettato! Avvio procedura di salvataggio e stage-out..."

    if [ -n "$RUN_PID" ] && kill -0 "$RUN_PID" 2>/dev/null; then
        echo "🛑 Arresto controllato del processo di validazione (PID: $RUN_PID)..."
        kill -SIGTERM "$RUN_PID" 2>/dev/null
        sleep 3
    fi

    if [ -d "$TEMP_DIR/results_validation" ]; then
        echo "📦 Stage-out: Sincronizzazione atomica dei risultati su $RESULTS_GLOBAL..."
        rsync -rlt --ignore-errors "$TEMP_DIR/results_validation/" "$RESULTS_GLOBAL/"
        sync
        echo "✅ Risultati salvati con successo in $RESULTS_GLOBAL."
    fi

    if [ -d "$TEMP_DIR" ]; then
        echo "🧹 Rimozione directory temporanea $TEMP_DIR..."
        rm -rf "$TEMP_DIR"
    fi

    echo "🏁 Procedura di uscita completata."
    exit 0
}

trap 'cleanup_job_scratch SIGTERM' SIGTERM
trap 'cleanup_job_scratch SIGINT'  SIGINT
trap 'cleanup_job_scratch SIGHUP'  SIGHUP
trap 'cleanup_job_scratch EXIT'    EXIT

echo "=========================================================="
echo "🎯 Validation Suite Config (4-GPU Precompute + Cached):"
echo "   • VAE Target Epoch:        $VAE_TARGET_EPOCH"
echo "   • Refiner Target Epoch:    $REFINER_TARGET_EPOCH"
echo "   • Cut Secs (int):          $CUT_SECS"
echo "   • Samples per Class:       $SAMPLES_PER_CLASS"
echo "   • Batch Size:              $BATCH_SIZE"
echo "   • Fractions:               $FRACTIONS"
echo "=========================================================="

echo "📦 Stage-in: Moving global WAV HDF5 datasets, CLAP weights and roberta-base..."
cp "$CLAP_SCRATCH_WEIGHTS" "$TEMP_DIR/work_dir/weights/CLAP_weights_2023.pth"
[ -f "$CLAP_BN0_CONSTANTS" ] && cp "$CLAP_BN0_CONSTANTS" "$TEMP_DIR/work_dir/weights/clap_bn0_constants.npz"
cp -r "$ROBERTA_PATH/." "$TEMP_DIR/roberta-base/"
cp "$DATASEC_GLOBAL/RAW_DATASET/raw_wav"/*.h5 "$TEMP_DIR/dataSEC/RAW_DATASET/raw_wav/" 2>/dev/null

# Stage-in selettivo Dual RVQ-VAE
VAE_ZERO_IDX=$(( VAE_TARGET_EPOCH - 1 ))
if [ -f "$VAE_MODELS_GLOBAL/dual_vae_epoch_${VAE_ZERO_IDX}.pt" ]; then
    VAE_STAGED="$VAE_MODELS_GLOBAL/dual_vae_epoch_${VAE_ZERO_IDX}.pt"
elif [ -f "$VAE_MODELS_GLOBAL/dual_vae_epoch_${VAE_TARGET_EPOCH}.pt" ]; then
    VAE_STAGED="$VAE_MODELS_GLOBAL/dual_vae_epoch_${VAE_TARGET_EPOCH}.pt"
else
    VAE_STAGED=$(ls -v "$VAE_MODELS_GLOBAL"/dual_vae_epoch_*.pt 2>/dev/null | tail -n 1)
fi
echo "📂 Staging VAE Checkpoint: $VAE_STAGED"
cp "$VAE_STAGED" "$TEMP_DIR/models/vae_model/dual_vae_epoch_${VAE_ZERO_IDX}.pt"

# Stage-in selettivo Refiner
REF_ZERO_IDX=$(( REFINER_TARGET_EPOCH - 1 ))
if [ -f "$REFINER_MODELS_GLOBAL/refiner_epoch_${REF_ZERO_IDX}.pt" ]; then
    REF_STAGED="$REFINER_MODELS_GLOBAL/refiner_epoch_${REF_ZERO_IDX}.pt"
elif [ -f "$REFINER_MODELS_GLOBAL/refiner_epoch_${REFINER_TARGET_EPOCH}.pt" ]; then
    REF_STAGED="$REFINER_MODELS_GLOBAL/refiner_epoch_${REFINER_TARGET_EPOCH}.pt"
else
    REF_STAGED=$(ls -v "$REFINER_MODELS_GLOBAL"/refiner_epoch_*.pt 2>/dev/null | tail -n 1)
fi
echo "📂 Staging Refiner Checkpoint: $REF_STAGED"
cp "$REF_STAGED" "$TEMP_DIR/models/refiner_model/refiner_epoch_${REF_ZERO_IDX}.pt"

export BASEDIR="$TEMP_DIR"
export NODE_TEMP_BASE_DIR="/tmp_data/dataSEC"
export VAL_CACHE_DIR="/tmp_data/val_cache"
export HF_HUB_OFFLINE=1
export CLAP_TEXT_ENCODER_PATH="/tmp_data/roberta-base"
export LOCAL_CLAP_WEIGHTS_PATH="/tmp_data/work_dir/weights/CLAP_weights_2023.pth"
export LOCAL_CLAP_BN0_CONSTANTS_PATH="/tmp_data/work_dir/weights/clap_bn0_constants.npz"
export LOCAL_VAE_CHECKPOINT="/tmp_data/models/vae_model/dual_vae_epoch_${VAE_ZERO_IDX}.pt"
export LOCAL_REFINER_CHECKPOINT="/tmp_data/models/refiner_model/refiner_epoch_${REF_ZERO_IDX}.pt"

export INJECT_OCTAVE="True"
export VERBOSE="False"
export NUMBA_CACHE_DIR="/tmp_data/numba_cache"
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

SING_EXEC=(
    singularity exec --nv --no-home
    --bind "/leonardo_scratch:/leonardo_scratch"
    --bind "$TEMP_DIR:/tmp_data"
    --bind "$PROJECT_DIR:/app" --pwd "/app"
    "$SIF_FILE"
)

CACHE_ARGS=(
    --cache_dir /tmp_data/val_cache
    --cut_secs "$CUT_SECS"
    --samples_per_class "$SAMPLES_PER_CLASS"
    --fractions $FRACTIONS
)

echo "🚀 Launching 4-GPU Precompute + Single-Device Analysis Suite..."

(
    set -e
    echo "=== [PRECOMPUTE] Building unified HDF5 validation cache across 4 GPUs ==="
    CUDA_VISIBLE_DEVICES=0 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --fractions 1 3 &
    P0=$!

    CUDA_VISIBLE_DEVICES=1 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --fractions 6 12 &
    P1=$!

    CUDA_VISIBLE_DEVICES=2 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --fractions 16 24 &
    P2=$!

    CUDA_VISIBLE_DEVICES=3 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --fractions 32 &
    P3=$!

    wait $P0 $P1 $P2 $P3

    echo "=== [PRECOMPUTE MP3] Building MP3 HDF5 cache across 4 GPUs ==="
    CUDA_VISIBLE_DEVICES=0 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache_mp3 --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --format_id 0 --fractions 1 3 &
    M0=$!

    CUDA_VISIBLE_DEVICES=1 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache_mp3 --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --format_id 0 --fractions 6 12 &
    M1=$!

    CUDA_VISIBLE_DEVICES=2 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache_mp3 --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --format_id 0 --fractions 16 24 &
    M2=$!

    CUDA_VISIBLE_DEVICES=3 "${SING_EXEC[@]}" python3 validation/precompute_validation_cache.py \
        --cache_dir /tmp_data/val_cache_mp3 --cut_secs "$CUT_SECS" --samples_per_class "$SAMPLES_PER_CLASS" \
        --batch_size "$BATCH_SIZE" --format_id 0 --fractions 32 &
    M3=$!

    wait $M0 $M1 $M2 $M3

    # Fissa il device 0 per tutti gli script successivi (coerenza totale)
    export CUDA_VISIBLE_DEVICES=0

    echo "=== [0/6] Unified Reconstruction Metrics (from cache) ==="
    "${SING_EXEC[@]}" python3 validation/reconstruction_metrics.py \
        "${CACHE_ARGS[@]}" \
        --output_dir /tmp_data/results_validation/reconstruction_metrics

    echo "=== [1/6] Stage-by-Stage Separability Audit (from cache) ==="
    "${SING_EXEC[@]}" python3 validation/stage_separability_audit.py \
        "${CACHE_ARGS[@]}" \
        --output_dir /tmp_data/results_validation/stage_separability

    echo "=== [2/6] Latent & CLAP UMAP/t-SNE Visualizations (from cache) ==="
    "${SING_EXEC[@]}" python3 validation/latent_and_embedding_umap.py \
        "${CACHE_ARGS[@]}" \
        --output_dir /tmp_data/results_validation/umap_tsne

    "${SING_EXEC[@]}" python3 validation/latent_and_embedding_umap.py \
        --cache_dir /tmp_data/val_cache_mp3 \
        --cut_secs "$CUT_SECS" \
        --samples_per_class "$SAMPLES_PER_CLASS" \
        --fractions 1 3 12 32 \
        --method tsne \
        --output_dir /tmp_data/results_validation/umap_tsne_mp3

    echo "=== [3/6] Failure Modes & Diagnostic Spectrograms (from cache) ==="
    "${SING_EXEC[@]}" python3 validation/failure_modes_spectrograms.py \
        "${CACHE_ARGS[@]}" \
        --top_k_pairs 4 \
        --output_dir /tmp_data/results_validation/failure_modes

    echo "=== [4/6] Target-vs-Spurious Acoustic Source Isolation (from cache) ==="
    "${SING_EXEC[@]}" python3 validation/target_source_isolation.py \
        "${CACHE_ARGS[@]}" \
        --n_splits 5 \
        --output_dir /tmp_data/results_validation/target_isolation

    echo "=== [5/6] Token & Codebook Macro-Band Diagnostics (from cache) ==="
    "${SING_EXEC[@]}" python3 validation/diagnose_latents.py \
        "${CACHE_ARGS[@]}" \
        --output_dir /tmp_data/results_validation/vae_latent_diagnostics

    echo "=== [6/6] WAV vs MP3 Synthetic Robustness Comparison ==="
    "${SING_EXEC[@]}" python3 validation/compare_wav_vs_mp3.py \
        --wav_cache_dir /tmp_data/val_cache \
        --mp3_cache_dir /tmp_data/val_cache_mp3 \
        --cut_secs "$CUT_SECS" \
        --samples_per_class "$SAMPLES_PER_CLASS" \
        --fractions $FRACTIONS \
        --n_splits 5 \
        --output_dir /tmp_data/results_validation/wav_vs_mp3
) &

RUN_PID=$!
wait "$RUN_PID"
RUN_STATUS=$?

exit $RUN_STATUS
