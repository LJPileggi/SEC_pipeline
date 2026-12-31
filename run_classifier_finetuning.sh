#!/bin/bash
#SBATCH --job-name=Finetune_And_Assess_All
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -p boost_usr_prod
#SBATCH -A IscrC_BrISkite_0

# ==============================================================================
# 1. PARAMETRI DI RIFERIMENTO PER IL TRAINING (train + es)
# ==============================================================================
REF_FORMAT=${1:-"wav"}
REF_OCTAVE=${2:-"12"}
INJECT_OCTAVE_CMD=${3:-"True"}
CUT_SECS=${4:-"7"}

if [ "$REF_OCTAVE" -eq 0 ]; then
    INJECT_OCTAVE_CMD="False"
fi

MY_USER=$(whoami)
BASEDIR="/leonardo_scratch/large/userexternal/${MY_USER}"
PROJECT_DIR="${BASEDIR}/SEC_pipeline"
DATASEC_DIR="${BASEDIR}/dataSEC"
EMB_BASE="${DATASEC_DIR}/PREPROCESSED_DATASET"
SIF_FILE="${PROJECT_DIR}/.containers/clap_pipeline.sif"
CONFIG_FILE="${PROJECT_DIR}/configs/config0.yaml"

ref_folder="${REF_OCTAVE}_octave"
local_suffix=""
if [ "$REF_OCTAVE" -ne 0 ] && [ "$INJECT_OCTAVE_CMD" = "False" ]; then
    ref_folder="${REF_OCTAVE}_octave_no_inject"
    local_suffix="_no_inject"
fi

MODEL_DIR="${PROJECT_DIR}/.models"
PRETRAINED_MODEL="${MODEL_DIR}/finetuned_model_Adam_0.01_7_secs.torch"
FINAL_MODEL_PATH="${MODEL_DIR}/finetuned_model_REF_${REF_FORMAT}_${REF_OCTAVE}oct_${CUT_SECS}s${local_suffix}.torch"
RESULTS_BASE="${DATASEC_DIR}/results_ref_${REF_FORMAT}_${REF_OCTAVE}oct_${CUT_SECS}s${local_suffix}"

TMP_DIR="${PROJECT_DIR}/.tmp_ft_${SLURM_JOB_ID:-$$}"
L_TMP="/tmp/ft_assess_${SLURM_JOB_ID:-$$}"
MEM_THRESHOLD_MB=4000

cleanup() {
    echo "🧹 [CLEANUP] Pulizia directory temporanee..."
    [ -d "$L_TMP" ] && rm -rf "$L_TMP"
    [ -d "$TMP_DIR" ] && rm -rf "$TMP_DIR"
}
trap cleanup EXIT SIGTERM SIGINT ERR

mkdir -p "$MODEL_DIR" "$RESULTS_BASE" "$TMP_DIR" "$L_TMP/embeddings"

export INJECT_OCTAVE="$INJECT_OCTAVE_CMD"
export FINAL_MODEL_PATH="$FINAL_MODEL_PATH"

# ==============================================================================
# 2. FASE 1: TRAINING SINGOLO (train + es sulla configurazione di riferimento)
# ==============================================================================
echo "========================================================================"
echo "🚀 FASE 1: Fine-Tuning singolo sulla configurazione di riferimento"
echo "   Ref: ${REF_FORMAT} | 1/${REF_OCTAVE}-oct | Inject: ${INJECT_OCTAVE_CMD} | Cut: ${CUT_SECS}s"
echo "   Model: ${FINAL_MODEL_PATH}"
echo "========================================================================"

singularity exec --nv --no-home \
    --bind "${BASEDIR}:/app" \
    --bind "${PROJECT_DIR}:/app/${PROJECT_DIR}" \
    --bind "${DATASEC_DIR}:/app/${DATASEC_DIR}" \
    --pwd "/app/${PROJECT_DIR}" \
    "$SIF_FILE" \
    python3 scripts/train_finetuned_classifier.py \
        --config_file "$CONFIG_FILE" \
        --audio_format "$REF_FORMAT" \
        --n_octave "$REF_OCTAVE" \
        --cut_secs "$CUT_SECS" \
        --pretrained_path "$PRETRAINED_MODEL"

if [ ! -f "$FINAL_MODEL_PATH" ]; then
    echo "❌ [ERROR] Modello non trovato dopo il training: $FINAL_MODEL_PATH"
    exit 1
fi
echo "✅ Fine-Tuning completato!"

# ==============================================================================
# 3. FASE 2: ASSESSMENT SU TUTTE LE FRAZIONI/FORMATI (solo combined_test.h5)
# ==============================================================================
echo ""
echo "========================================================================"
echo "📊 FASE 2: Model Assessment di quell'unico modello su tutti i test set"
echo "========================================================================"

cd "${EMB_BASE}"
if [ "$REF_OCTAVE" -eq 0 ]; then
    mapfile -t H5_TEST_LIST < <(find . -type f -path "*/0_octave/${CUT_SECS}_secs/combined_test.h5" | sed 's|^\./||' | sort)
elif [ "$INJECT_OCTAVE_CMD" = "False" ]; then
    mapfile -t H5_TEST_LIST < <(find . -type f -path "*/${CUT_SECS}_secs/combined_test.h5" -path "*no_inject*" ! -path "*0_octave*" | sed 's|^\./||' | sort)
else
    mapfile -t H5_TEST_LIST < <(find . -type f -path "*/${CUT_SECS}_secs/combined_test.h5" ! -path "*no_inject*" ! -path "*0_octave*" | sed 's|^\./||' | sort)
fi
cd "$PROJECT_DIR"

TOTAL_FILES=${#H5_TEST_LIST[@]}
echo "📂 Trovate ${TOTAL_FILES} configurazioni di test da valutare."

CURRENT_IDX=0
while [ $CURRENT_IDX -lt $TOTAL_FILES ]; do
    BATCH_SIZE_MB=0
    CURRENT_BATCH=()
    rm -rf "$L_TMP/embeddings"/*

    while [ $CURRENT_IDX -lt $TOTAL_FILES ]; do
        FILE_REL_TEST=${H5_TEST_LIST[$CURRENT_IDX]}
        FILE_ABS_TEST="${EMB_BASE}/${FILE_REL_TEST}"
        FILE_SIZE_MB=$(du -m "$FILE_ABS_TEST" | cut -f1)

        if [ $((BATCH_SIZE_MB + FILE_SIZE_MB)) -gt $MEM_THRESHOLD_MB ] && [ ${#CURRENT_BATCH[@]} -gt 0 ]; then
            break
        fi

        DIR_REL=$(dirname "$FILE_REL_TEST")
        mkdir -p "$L_TMP/embeddings/$DIR_REL"
        cp "$FILE_ABS_TEST" "$L_TMP/embeddings/$FILE_REL_TEST" || break

        CURRENT_BATCH+=("$FILE_REL_TEST")
        BATCH_SIZE_MB=$((BATCH_SIZE_MB + FILE_SIZE_MB))
        CURRENT_IDX=$((CURRENT_IDX + 1))
    done

    singularity exec --nv --no-home \
        --bind "$PROJECT_DIR:/app" \
        --bind "$L_TMP:/tmp_node" \
        --bind "$RESULTS_BASE:$RESULTS_BASE" \
        --pwd "/app" \
        "$SIF_FILE" \
        python3 /app/scripts/finetuned_model_assessment.py \
            --local_root "/tmp_node/embeddings" \
            --model_path "$FINAL_MODEL_PATH" \
            --results_base "$RESULTS_BASE" \
            --config_path "/app/configs/config0.yaml" \
            --batch_list "${CURRENT_BATCH[@]}"
done

# ==============================================================================
# 4. FASE 3: AGGREGAZIONE E STAMPA A SCHERMO
# ==============================================================================
cat << 'EOF' > "${TMP_DIR}/metrics_aggregator.py"
import os, sys, glob, pandas as pd

def aggregate(results_base):
    files = glob.glob(os.path.join(results_base, "**", "assessment_metrics.csv"), recursive=True)
    all_res = []
    for f in files:
        rel_path = os.path.relpath(f, results_base)
        parts = rel_path.split(os.sep)
        if len(parts) >= 4:
            df = pd.read_csv(f)
            cols = [c for c in ["accuracy", "precision", "recall", "f05"] if c in df.columns]
            df = df[cols]
            df["format"] = parts[0]
            df["n_octaves"] = parts[1].replace("_no_inject", "")
            df["cut_secs"] = parts[2]
            df["injection"] = "False" if "no_inject" in parts[1] else "True"
            all_res.append(df)

    if not all_res:
        print("⚠️ Nessun file assessment_metrics.csv trovato.")
        return

    final_df = pd.concat(all_res, ignore_index=True).sort_values(by="f05", ascending=False)
    out_csv = os.path.join(results_base, "GLOBAL_ASSESSMENT_REPORT.csv")
    final_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 72)
    print("🏆 GLOBAL ASSESSMENT REPORT (ordinato per F0.5):")
    print("=" * 72)
    print(final_df.to_string(index=False))
    print("=" * 72)
    print(f"📁 Salvato in: {out_csv}\n")

if __name__ == "__main__":
    aggregate(sys.argv[1])
EOF

singularity exec --no-home --bind "$RESULTS_BASE:$RESULTS_BASE" --bind "$TMP_DIR:/tmp_scripts" "$SIF_FILE" \
    python3 /tmp_scripts/metrics_aggregator.py "$RESULTS_BASE"

echo "✅ Pipeline completata!"
