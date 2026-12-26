import os
import sys
import argparse
import huggingface_hub
import transformers
import msclap

current_dir = os.path.dirname(os.path.abspath(__file__))
src_root = os.path.abspath(os.path.join(current_dir, ".."))
if src_root not in sys.path:
    sys.path.insert(0, src_root)


def universal_path_redirect(*args, **kwargs):
    weights_path = os.getenv("LOCAL_CLAP_WEIGHTS_PATH")
    text_path = os.getenv("CLAP_TEXT_ENCODER_PATH")

    if any(x for x in args if "msclap" in str(x)) or "CLAP_weights" in str(kwargs):
        return weights_path

    filename = kwargs.get("filename") or (args[1] if len(args) > 1 else None)
    if filename and text_path:
        return os.path.join(text_path, str(filename))

    return text_path


huggingface_hub.hf_hub_download = universal_path_redirect
transformers.utils.hub.cached_file = universal_path_redirect
transformers.utils.hub.hf_hub_download = universal_path_redirect
msclap.CLAPWrapper.hf_hub_download = universal_path_redirect

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.utils import get_config_from_yaml
from src.models import (
    CLAP_initializer,
    spectrogram_n_octaveband_generator_gpu,
    spectrogram_to_audio_batch,
    extract_clap_embedding_from_reconstructed_mel,
)
from src.filterbank_diffusion.data.dataset import DistributedAudioRAWDataset, SEGMENT_DURATION
from src.filterbank_vae.pipeline.spectral import OnlineSpectrogramPipeline
from src.filterbank_vae.models.vae import MelVQVAE, OctaveVQVAE
from src.filterbank_refiner.models.unet_refiner import MelRefinerUNet

FIXED_CUT_SECS = 7
FIXED_SAMPLES_PER_CLASS = 50
DEFAULT_LATENT_DIM = 256
DEFAULT_NUM_EMBEDDINGS = 1024
DEFAULT_NUM_QUANTIZERS = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute unified HDF5 validation cache for all validation scripts"
    )
    parser.add_argument("--vae_checkpoint", type=str, default=os.environ.get("LOCAL_VAE_CHECKPOINT", ""))
    parser.add_argument("--refiner_checkpoint", type=str, default=os.environ.get("LOCAL_REFINER_CHECKPOINT", ""))
    parser.add_argument("--cut_secs", type=int, default=FIXED_CUT_SECS)
    parser.add_argument("--samples_per_class", type=int, default=FIXED_SAMPLES_PER_CLASS)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--fractions", type=int, nargs="+", default=[1, 3, 6, 12, 16, 24, 32])
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=os.environ.get("VAL_CACHE_DIR", "/tmp_data/val_cache"),
    )
    return parser.parse_args()


def resolve_checkpoint(explicit_path, env_var, fallback_dir, prefix):
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path
    env_p = os.environ.get(env_var, "")
    if env_p and os.path.exists(env_p):
        return env_p
    if os.path.exists(fallback_dir):
        pts = [f for f in os.listdir(fallback_dir) if f.startswith(prefix) and f.endswith(".pt")]
        if pts:
            pts.sort(key=lambda x: int(x.replace(prefix, "").replace(".pt", "")))
            return os.path.join(fallback_dir, pts[-1])
    raise FileNotFoundError(f"Checkpoint not found for prefix '{prefix}' (checked: {explicit_path}, {fallback_dir})")


def pool_feature_map(tensor):
    """[B, C, H, W] -> [B, C*2] L2-normalised (mean + std across time after freq mean)."""
    freq_mean = tensor.mean(dim=2)
    t_mean = freq_mean.mean(dim=-1)
    t_std = freq_mean.std(dim=-1)
    pooled = torch.cat([t_mean, t_std], dim=-1)
    return F.normalize(pooled.float(), p=2, dim=-1)


def compute_spectral_metrics_batch(pred, target, eps=1e-8):
    diff = pred - target
    mae = torch.abs(diff).mean(dim=(1, 2, 3))
    mse = (diff ** 2).mean(dim=(1, 2, 3))
    rmse = torch.sqrt(mse + eps)

    frob = torch.norm(diff.flatten(1), p=2, dim=1)
    tgt_norm = torch.norm(target.flatten(1), p=2, dim=1) + eps
    snr = 20.0 * torch.log10(tgt_norm / (frob + eps))

    pred_peak = torch.amax(torch.abs(pred), dim=(1, 2, 3))
    tgt_peak = torch.amax(torch.abs(target), dim=(1, 2, 3)) + eps
    peak_ratio = pred_peak / tgt_peak

    p_flat = F.softmax(target.flatten(1), dim=1)
    q_log = F.log_softmax(pred.flatten(1), dim=1)
    kl_div = F.kl_div(q_log, p_flat, reduction="none").sum(dim=1)

    return {
        "mae": mae.cpu().numpy().astype(np.float32),
        "mse": mse.cpu().numpy().astype(np.float32),
        "rmse": rmse.cpu().numpy().astype(np.float32),
        "frobenius": frob.cpu().numpy().astype(np.float32),
        "snr_db": snr.cpu().numpy().astype(np.float32),
        "peak_ratio": peak_ratio.cpu().numpy().astype(np.float32),
        "kl_div": kl_div.cpu().numpy().astype(np.float32),
    }


def main():
    args = parse_args()
    cut_secs = int(args.cut_secs)
    assert int(SEGMENT_DURATION) == cut_secs, (
        f"SEGMENT_DURATION ({int(SEGMENT_DURATION)}s) deve coincidere con cut_secs={cut_secs}."
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.cache_dir, exist_ok=True)

    classes_list, _, _, _, sampling_rate, ref, _, seed, center_freqs, _, _ = get_config_from_yaml("config0.yaml")
    classes_sorted = sorted(classes_list)

    vae_ckpt_path = resolve_checkpoint(
        args.vae_checkpoint,
        "LOCAL_VAE_CHECKPOINT",
        os.path.join(src_root, ".models", "vae_model"),
        "dual_vae_epoch_",
    )
    ref_ckpt_path = resolve_checkpoint(
        args.refiner_checkpoint,
        "LOCAL_REFINER_CHECKPOINT",
        os.path.join(src_root, ".models", "refiner_model"),
        "refiner_epoch_",
    )

    ckpt_vae = torch.load(vae_ckpt_path, map_location=device)
    l_dim = int(ckpt_vae.get("latent_dim", DEFAULT_LATENT_DIM))
    n_emb = int(ckpt_vae.get("num_embeddings", DEFAULT_NUM_EMBEDDINGS))
    n_q = int(ckpt_vae.get("num_quantizers", DEFAULT_NUM_QUANTIZERS))
    c_cost = float(ckpt_vae.get("commitment_cost", 0.25))

    mel_vae = MelVQVAE(
        base_channels=64,
        latent_dim=l_dim,
        num_embeddings=n_emb,
        num_quantizers=n_q,
        commitment_cost=c_cost,
    ).to(device)
    octave_vae = OctaveVQVAE(
        base_channels=64,
        latent_dim=l_dim,
        num_embeddings=n_emb,
        num_quantizers=n_q,
        commitment_cost=c_cost,
        shared_quantizer=mel_vae.quantizer,
    ).to(device)

    mel_vae.load_state_dict({k.replace("module.", ""): v for k, v in ckpt_vae["mel_vae_state_dict"].items()})
    octave_vae.load_state_dict({k.replace("module.", ""): v for k, v in ckpt_vae["octave_vae_state_dict"].items()})
    mel_vae.eval()
    octave_vae.eval()

    refiner = MelRefinerUNet(in_channels=1, out_channels=1, base_channels=32).to(device)
    ckpt_ref = torch.load(ref_ckpt_path, map_location=device)
    refiner.load_state_dict({k.replace("module.", ""): v for k, v in ckpt_ref["refiner_state_dict"].items()})
    refiner.eval()

    weights_path = os.environ.get("LOCAL_CLAP_WEIGHTS_PATH", ".clap_weights/CLAP_weights_2023.pth")
    spectral_pipeline = OnlineSpectrogramPipeline(
        weights_path=weights_path, sample_rate=sampling_rate, device=device
    ).to(device)
    clap_model, _, _ = CLAP_initializer(device=device, use_cuda=(device.type == "cuda"))
    clap_model.clap.to(device)
    clap_model.clap.eval()

    node_base = os.environ.get("NODE_TEMP_BASE_DIR", os.path.join(os.environ.get("BASEDIR", "/tmp"), "dataSEC"))
    raw_dataset_root = os.path.join(node_base, "RAW_DATASET", "raw_wav")
    test_dataset = DistributedAudioRAWDataset(
        base_dir=raw_dataset_root, split="test", target_samples_per_class=args.samples_per_class
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    for fraction in args.fractions:
        out_h5 = os.path.join(args.cache_dir, f"fraction_1_{fraction}.h5")
        if os.path.exists(out_h5):
            print(f"[CACHE] File gia' presente, salto 1/{fraction}-oct: {out_h5}", flush=True)
            continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        print(
            f"\n[CACHE] Precomputing 1/{fraction}-octave "
            f"(cut_secs={cut_secs}, {args.samples_per_class} samples/class)...",
            flush=True,
        )

        labels_buf = []
        pool_bufs = {
            "0_octave_input": [],
            "1a_latent_zq_octave": [],
            "1b_latent_zq_mel_oracle": [],
            "1c_latent_ze_octave": [],
            "1d_latent_ze_mel_oracle": [],
            "2a_mel_cross_raw": [],
            "2b_mel_refined": [],
            "2c_mel_oracle": [],
        }
        emb_bufs = {
            "naive": [],
            "cross_raw": [],
            "refined": [],
            "oracle": [],
        }
        spec_bufs = {
            "oct": [],
            "cross_raw": [],
            "refined": [],
            "oracle": [],
        }
        idx_mel_buf, idx_oct_buf = [], []
        macro_l2_buf, macro_cos_buf = [], []
        lat_metrics_buf = {
            "latent_ze_l2": [],
            "latent_ze_cos": [],
            "latent_zq_l2": [],
            "latent_zq_cos": [],
        }
        tok_acc_buf = [[] for _ in range(n_q)]
        spec_metrics_buf = {}

        with torch.inference_mode():
            for raw_audio, class_labels in test_dataloader:
                raw_audio = raw_audio.to(device, non_blocking=True)
                labels_buf.append(class_labels.numpy().astype(np.int64))

                x_mel_oracle, x_oct_pchip = spectral_pipeline(
                    raw_audio, format_id=1, fraction_id=fraction, device=device
                )
                specs_gpu = spectrogram_n_octaveband_generator_gpu(
                    raw_audio.float(), sampling_rate, fraction, center_freqs=center_freqs, ref=ref, device=device
                )

                # Dual RVQ-VAE forward
                z_e_mel = mel_vae.encoder(x_mel_oracle)
                z_q_mel, _, idx_mel = mel_vae.quantizer(z_e_mel, update_ema=False)
                x_mel_auto = mel_vae.decoder(z_q_mel)

                z_e_oct = octave_vae.encoder(x_oct_pchip)
                z_q_oct, _, idx_oct = octave_vae.quantizer(z_e_oct, update_ema=False)
                x_oct_auto = octave_vae.decoder(z_q_oct)

                x_mel_cross_raw = mel_vae.decoder(z_q_oct)
                x_mel_refined = refiner(x_mel_cross_raw)

                # CLAP Embeddings (1024-D L2-normalised)
                resampled_naive = spectrogram_to_audio_batch(specs_gpu, sampling_rate)
                out_naive = clap_model.clap.audio_encoder(resampled_naive)
                emb_naive = out_naive[0] if isinstance(out_naive, (tuple, list)) else out_naive
                if emb_naive.dim() > 2:
                    emb_naive = emb_naive.squeeze(1)

                emb_cross_raw = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_cross_raw, clap_model=clap_model, target_time=1140, device=device
                )
                emb_refined = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_refined, clap_model=clap_model, target_time=1140, device=device
                )
                emb_oracle = extract_clap_embedding_from_reconstructed_mel(
                    mel_reconstructed=x_mel_oracle, clap_model=clap_model, target_time=1140, device=device
                )

                emb_bufs["naive"].append(F.normalize(emb_naive.float(), p=2, dim=-1).cpu().numpy().astype(np.float32))
                emb_bufs["cross_raw"].append(F.normalize(emb_cross_raw.float(), p=2, dim=-1).cpu().numpy().astype(np.float32))
                emb_bufs["refined"].append(F.normalize(emb_refined.float(), p=2, dim=-1).cpu().numpy().astype(np.float32))
                emb_bufs["oracle"].append(F.normalize(emb_oracle.float(), p=2, dim=-1).cpu().numpy().astype(np.float32))

                # Pooled descriptors
                pool_bufs["0_octave_input"].append(pool_feature_map(x_oct_pchip).cpu().numpy().astype(np.float32))
                pool_bufs["1a_latent_zq_octave"].append(pool_feature_map(z_q_oct).cpu().numpy().astype(np.float32))
                pool_bufs["1b_latent_zq_mel_oracle"].append(pool_feature_map(z_q_mel).cpu().numpy().astype(np.float32))
                pool_bufs["1c_latent_ze_octave"].append(pool_feature_map(z_e_oct).cpu().numpy().astype(np.float32))
                pool_bufs["1d_latent_ze_mel_oracle"].append(pool_feature_map(z_e_mel).cpu().numpy().astype(np.float32))
                pool_bufs["2a_mel_cross_raw"].append(pool_feature_map(x_mel_cross_raw).cpu().numpy().astype(np.float32))
                pool_bufs["2b_mel_refined"].append(pool_feature_map(x_mel_refined).cpu().numpy().astype(np.float32))
                pool_bufs["2c_mel_oracle"].append(pool_feature_map(x_mel_oracle).cpu().numpy().astype(np.float32))

                # Spectrograms (float16) for failure_modes_spectrograms.py
                spec_bufs["oct"].append(x_oct_pchip[:, 0].cpu().numpy().astype(np.float16))
                spec_bufs["cross_raw"].append(x_mel_cross_raw[:, 0].cpu().numpy().astype(np.float16))
                spec_bufs["refined"].append(x_mel_refined[:, 0].cpu().numpy().astype(np.float16))
                spec_bufs["oracle"].append(x_mel_oracle[:, 0].cpu().numpy().astype(np.float16))

                # Token indices (int16) for diagnose_latents.py
                idx_mel_buf.append(idx_mel.cpu().numpy().astype(np.int16))
                idx_oct_buf.append(idx_oct.cpu().numpy().astype(np.int16))

                # Latent alignment metrics (global)
                lat_metrics_buf["latent_ze_l2"].append(
                    torch.norm(z_e_mel - z_e_oct, p=2, dim=1).mean(dim=(1, 2)).cpu().numpy().astype(np.float32)
                )
                lat_metrics_buf["latent_ze_cos"].append(
                    F.cosine_similarity(z_e_mel, z_e_oct, dim=1).mean(dim=(1, 2)).cpu().numpy().astype(np.float32)
                )
                lat_metrics_buf["latent_zq_l2"].append(
                    torch.norm(z_q_mel - z_q_oct, p=2, dim=1).mean(dim=(1, 2)).cpu().numpy().astype(np.float32)
                )
                lat_metrics_buf["latent_zq_cos"].append(
                    F.cosine_similarity(z_q_mel, z_q_oct, dim=1).mean(dim=(1, 2)).cpu().numpy().astype(np.float32)
                )

                # Macro-band latent metrics (4 bands) for diagnose_latents.py
                H_lat = z_q_mel.shape[2]
                macro_bins = H_lat // 4
                b_l2_list, b_cos_list = [], []
                for m_idx in range(4):
                    h0, h1 = m_idx * macro_bins, (m_idx + 1) * macro_bins
                    l2_b = torch.norm(z_q_mel[:, :, h0:h1, :] - z_q_oct[:, :, h0:h1, :], p=2, dim=1).mean(dim=(1, 2))
                    cos_b = F.cosine_similarity(z_e_mel[:, :, h0:h1, :], z_e_oct[:, :, h0:h1, :], dim=1).mean(dim=(1, 2))
                    b_l2_list.append(l2_b.cpu().numpy().astype(np.float32))
                    b_cos_list.append(cos_b.cpu().numpy().astype(np.float32))
                macro_l2_buf.append(np.stack(b_l2_list, axis=1))
                macro_cos_buf.append(np.stack(b_cos_list, axis=1))

                # RVQ token accuracy per stage
                for q in range(n_q):
                    acc_q = (idx_mel[:, q] == idx_oct[:, q]).float().mean(dim=(1, 2)).cpu().numpy().astype(np.float32) * 100.0
                    tok_acc_buf[q].append(acc_q)

                # Spectral metrics per branch
                for prefix, pred, tgt in [
                    ("mel_auto", x_mel_auto, x_mel_oracle),
                    ("mel_cross_raw", x_mel_cross_raw, x_mel_oracle),
                    ("mel_refined", x_mel_refined, x_mel_oracle),
                    ("oct_auto", x_oct_auto, x_oct_pchip),
                ]:
                    m_dict = compute_spectral_metrics_batch(pred, tgt)
                    for mk, mv in m_dict.items():
                        full_k = f"{prefix}_{mk}"
                        spec_metrics_buf.setdefault(full_k, []).append(mv)

        with h5py.File(out_h5, "w") as hf:
            hf.attrs["cut_secs"] = cut_secs
            hf.attrs["fraction"] = int(fraction)
            hf.attrs["samples_per_class"] = int(args.samples_per_class)
            hf.attrs["num_quantizers"] = n_q
            hf.attrs["num_embeddings"] = n_emb
            hf.attrs["latent_dim"] = l_dim
            hf.create_dataset("classes", data=np.array([c.encode("utf-8") for c in classes_sorted]))
            hf.create_dataset("y_true", data=np.concatenate(labels_buf, axis=0))

            grp_pool = hf.create_group("pooled")
            for k, v in pool_bufs.items():
                grp_pool.create_dataset(k, data=np.concatenate(v, axis=0))

            grp_emb = hf.create_group("clap_embeddings")
            for k, v in emb_bufs.items():
                grp_emb.create_dataset(k, data=np.concatenate(v, axis=0))

            grp_spec = hf.create_group("spectrograms")
            for k, v in spec_bufs.items():
                grp_spec.create_dataset(k, data=np.concatenate(v, axis=0))

            grp_tok = hf.create_group("tokens")
            grp_tok.create_dataset("indices_mel", data=np.concatenate(idx_mel_buf, axis=0))
            grp_tok.create_dataset("indices_oct", data=np.concatenate(idx_oct_buf, axis=0))
            for q in range(n_q):
                grp_tok.create_dataset(f"tok_acc_q{q}_pct", data=np.concatenate(tok_acc_buf[q], axis=0))

            grp_lat = hf.create_group("latent_metrics")
            for k, v in lat_metrics_buf.items():
                grp_lat.create_dataset(k, data=np.concatenate(v, axis=0))
            grp_lat.create_dataset("macro_band_l2", data=np.concatenate(macro_l2_buf, axis=0))
            grp_lat.create_dataset("macro_band_cos", data=np.concatenate(macro_cos_buf, axis=0))

            grp_smet = hf.create_group("spectral_metrics")
            for k, v in spec_metrics_buf.items():
                grp_smet.create_dataset(k, data=np.concatenate(v, axis=0))

        print(f"  [OK] Cache salvata in: {out_h5}", flush=True)

    test_dataset.close()
    print("\n[CACHE] Precompute completato per tutte le frazioni.\n", flush=True)


if __name__ == "__main__":
    main()
