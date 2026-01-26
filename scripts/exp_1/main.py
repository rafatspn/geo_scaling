from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.exp_1.data import build_text_manifest, load_token_blocks, pack_token_blocks_from_manifest
from scripts.exp_1.eval_loss import eval_nll_on_blocks
from scripts.exp_1.features import compute_object_features, features_cache_path, load_features_npz, save_features_npz
from scripts.exp_1.model_utils import model_supports_seq_len, parse_pythia_size, parse_step
from scripts.exp_1.utils import ensure_dir, json_dump, json_load, now_ts, set_torch_matmul_precision_if_available, sha1_str

from scripts.exp_1.analysis.splits import make_ood_stress_split, make_size_holdout_split, make_time_holdout_split
from scripts.exp_1.analysis.baselines import fit_scaling_baseline, build_early_loss_features
from scripts.exp_1.analysis.predictors import fit_ridge_with_pca
from scripts.exp_1.analysis.metrics import mae, mse, rank_corr_at_fixed_step
from scripts.exp_1.analysis.permutation import permute_features
from scripts.exp_1.analysis.bootstrap import bootstrap_ci


def _manifest_meta_path(out_dir: str) -> str:
    return str(Path(out_dir) / "manifest_meta.json")


def _hf_load(model_id: str, cache_dir: str, revision:str = None):
    hf_cd = str(Path(cache_dir) / "hf_home")
    Path(hf_cd).mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, cache_dir=hf_cd)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    if revision:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=None,
            device_map=None,
            cache_dir=hf_cd
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=None, device_map=None, cache_dir=hf_cd)

    return model, tok


def _param_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def cmd_prep_manifest(args: argparse.Namespace) -> None:
    cache_dir = ensure_dir(args.cache_dir)
    out_dir = ensure_dir(args.out_dir)

    manifest_path = build_text_manifest(
        cache_dir=cache_dir,
        hf_dataset=args.hf_dataset,
        hf_subset=args.hf_subset,
        hf_split=args.hf_split,
        hf_text_field=args.hf_text_field,
        num_text_docs=int(args.num_text_docs),
        shuffle_docs=False,
        data_seed=123,
    )

    meta = {
        "hf_dataset": args.hf_dataset,
        "hf_subset": args.hf_subset,
        "hf_split": args.hf_split,
        "hf_text_field": args.hf_text_field,
        "seq_len": int(args.seq_len),
        "num_text_docs": int(args.num_text_docs),
        "manifest_path": manifest_path,
        "created_at": now_ts(),
    }
    json_dump(meta, _manifest_meta_path(out_dir))
    print(f"[OK] manifest ready: {manifest_path}")


def _load_manifest_meta(out_dir: str) -> Dict:
    mp = _manifest_meta_path(out_dir)
    if not Path(mp).exists():
        raise FileNotFoundError(f"Missing {mp}. Run prep_manifest first.")
    return json_load(mp)


def cmd_run_one(args: argparse.Namespace) -> None:
    set_torch_matmul_precision_if_available()

    cache_dir = ensure_dir(args.cache_dir)
    out_dir = ensure_dir(args.out_dir)
    ensure_dir(Path(out_dir) / "per_model")

    meta = _load_manifest_meta(out_dir)
    manifest_path = meta["manifest_path"]

    model_id = args.model_id
    revision = args.revision
    model_key = f"{model_id}@{revision or 'main'}"
    seq_len = int(args.seq_len)
    num_blocks = int(args.num_blocks)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    amp_dtype = dtype_map.get(args.dtype, torch.bfloat16)
    use_amp = (device.type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))

    try:
        if revision:
            model, tok = _hf_load(model_id, cache_dir, revision)
        else:
            model, tok = _hf_load(model_id, cache_dir=cache_dir) 
    except Exception as e:
        print(f"[SKIP] cannot load {model_id}: {e}")
        return

    if not model_supports_seq_len(model.config, seq_len):
        print(f"[SKIP] {model_id} max_position_embeddings<{seq_len}")
        return

    model.to(device)
    model.eval()

    params = _param_count(model)
    # step = parse_step(model_id)

    family = "controlled" if "EleutherAI/pythia-" in model_id else "ood"
    size = parse_pythia_size(model_id) if family == "controlled" else "ood"

    # Token blocks cache
    tok_blocks_path = pack_token_blocks_from_manifest(
        cache_dir=cache_dir,
        model_id=model_id,
        manifest_path=manifest_path,
        seq_len=seq_len,
        num_blocks=num_blocks,
        tokenizer=tok,
    )
    blocks = load_token_blocks(tok_blocks_path)

    # Step 2 target: NLL
    loss_res = eval_nll_on_blocks(
        model=model,
        blocks=blocks,
        batch_size=int(args.loss_batch_size),
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )

    # Step 6: geometry features
    if revision:
        feat_path = features_cache_path(cache_dir, model_id, tok_blocks_path, revision)
    else:
        feat_path = features_cache_path(cache_dir, model_id, tok_blocks_path, '')
        
    if Path(feat_path).exists():
        feats = load_features_npz(feat_path)
    else:
        feats = compute_object_features(
            model=model,
            token_blocks=blocks,
            geom_batch_size=int(args.geom_batch_size),
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            max_tokens_per_layer=256,
            seed_base=0,
        )
        save_features_npz(feat_path, feats)

    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row = {
        "model_id": model_id,
        "family": family,
        "size": size,
        "step": revision,
        "params": int(params),
        "nll": float(loss_res.nll),
        "tok_blocks_path": tok_blocks_path,
        "feat_path": feat_path,
    }
    row.update(feats)

    hid = sha1_str(model_key)[:16]
    # out_row = str(Path(out_dir) / "per_model" / f"row_{hid}.json")
    out_row = Path(out_dir) / "per_model" / f"row_{hid}.json"
    json_dump(row, out_row)
    print(f"[OK] wrote {out_row}")


# def cmd_merge_rows(args: argparse.Namespace) -> None:
#     """
#     Merges per-model row JSON files -> exp1_dataset.csv
#     Also computes early_nll per controlled size (earliest step).
#     """
#     out_dir = ensure_dir(args.out_dir)
#     rows_dir = Path(out_dir) / "per_model"
#     if not rows_dir.exists():
#         raise FileNotFoundError(f"Missing {rows_dir}. Run run_one jobs first.")

#     paths = sorted(rows_dir.glob("row_*.json"))
#     if not paths:
#         raise FileNotFoundError(f"No row_*.json in {rows_dir}")

#     rows = []
#     for p in paths:
#         rows.append(json_load(str(p)))

#     df = pd.DataFrame(rows)
#     df = df.drop_duplicates(subset=["model_id"], keep="first").reset_index(drop=True)

#     # Early-loss baseline support: earliest nll within size (controlled only)
#     df["early_nll"] = np.nan
#     for size, g in df[df["family"] == "controlled"].groupby("size"):
#         if g.empty:
#             continue
#         early_idx = g["step"].astype(int).idxmin()
#         early = float(df.loc[early_idx, "nll"])
#         df.loc[g.index, "early_nll"] = early

#     out_csv = str(Path(out_dir) / "exp1_dataset.csv")
#     df.to_csv(out_csv, index=False)
#     print(f"[OK] merged -> {out_csv} rows={len(df)}")

def _step_to_int(step: str) -> int:
    s = str(step).strip().lower()
    if s == "main":
        return 143000
    if s.startswith("step"):
        s = s[4:]
    return int(s)

def cmd_merge_rows(args: argparse.Namespace) -> None:
    out_dir = ensure_dir(args.out_dir)
    rows_dir = Path(out_dir) / "per_model"
    if not rows_dir.exists():
        raise FileNotFoundError(f"Missing {rows_dir}. Run run_one jobs first.")

    paths = sorted(rows_dir.glob("row_*.json"))
    if not paths:
        raise FileNotFoundError(f"No row_*.json in {rows_dir}")

    rows = [json_load(str(p)) for p in paths]
    df = pd.DataFrame(rows)

    if "model_id" not in df.columns:
        raise KeyError("Missing 'model_id' in row JSON.")
    if "step" not in df.columns:
        raise KeyError("Missing 'step' in row JSON. Expected 'step0', 'step128', ...")

    df["step_int"] = df["step"].apply(_step_to_int).astype(int)

    df["model_key"] = df["model_id"].astype(str) + "@" + df["step"].astype(str)

    df = df.drop_duplicates(subset=["model_key"], keep="first").reset_index(drop=True)

    # ---- Early-loss baseline support: earliest nll within size (controlled only) ----
    # df["early_nll"] = np.nan
    # if "family" in df.columns and "size" in df.columns and "nll" in df.columns:
    #     controlled = df[df["family"] == "controlled"]
    #     for size, g in controlled.groupby("size"):
    #         if g.empty:
    #             continue
    #         early_idx = g["step_int"].idxmin()
    #         early_val = float(df.loc[early_idx, "nll"])
    #         df.loc[g.index, "early_nll"] = early_val

    out_csv = str(Path(out_dir) / "exp1_dataset.csv")
    df.to_csv(out_csv, index=False)
    print(f"[OK] merged -> {out_csv} rows={len(df)}")

def cmd_fit(args: argparse.Namespace) -> None:
    out_dir = ensure_dir(args.out_dir)
    df_path = str(Path(out_dir) / "exp1_dataset.csv")
    if not Path(df_path).exists():
        raise FileNotFoundError(f"Missing {df_path}. Run merge_rows first.")

    df = pd.read_csv(df_path)

    df["early_nll"] = np.nan
    if "family" in df.columns and "size" in df.columns and "nll" in df.columns:
        controlled = df[df["family"] == "controlled"]
        for size, g in controlled.groupby("size"):
            if g.empty:
                continue
            early_idx = g["step_int"].idxmin()
            early_val = float(df.loc[early_idx, "nll"])
            df.loc[g.index, "early_nll"] = early_val

    y = df["nll"].astype(float).values

    target_mode = str(args.target_mode).strip().lower()
    if target_mode not in ("residual", "direct"):
        raise ValueError("--target_mode must be residual or direct")

    size_holdout = [x.strip() for x in args.size_holdout.split(",") if x.strip()]
    frac = float(args.time_holdout_frac)

    # splits = [
    #     make_size_holdout_split(df, size_holdout=size_holdout),
    #     make_time_holdout_split(df, frac=frac),
    #     make_ood_stress_split(df),
    # ]

    splits = [
        make_size_holdout_split(df, size_holdout=size_holdout),
        make_time_holdout_split(df, frac=frac),
    ]

    ridge_alphas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    pca_dim = int(args.pca_dim)

    results = []
    for sp in splits:
        df_tr = df.iloc[sp.train_idx].copy()
        df_te = df.iloc[sp.test_idx].copy()
        y_tr = y[sp.train_idx]
        y_te = y[sp.test_idx]

        scaling = fit_scaling_baseline(df_tr, y_tr)
        yhat_base_tr = scaling.predict(df_tr)
        yhat_base_te = scaling.predict(df_te)

        if target_mode == "residual":
            t_tr = y_tr - yhat_base_tr
        else:
            t_tr = y_tr

        # baseline: baseline + early loss (+ step)
        Xel_tr = build_early_loss_features(df_tr)
        Xel_te = build_early_loss_features(df_te)

        best_el = None
        best_mse = None
        for a in ridge_alphas:
            m = Ridge(alpha=a, random_state=0)
            m.fit(Xel_tr, t_tr)
            pred = m.predict(Xel_tr)
            msev = float(np.mean((pred - t_tr) ** 2))
            if best_mse is None or msev < best_mse:
                best_mse = msev
                best_el = m

        el_pred = best_el.predict(Xel_te)
        full_pred = (yhat_base_te + el_pred) if target_mode == "residual" else el_pred

        results.append(
            {"split": sp.name, "model": "baseline+early_loss", "mae": mae(y_te, full_pred), "mse": mse(y_te, full_pred),
             "rankcorr_step": rank_corr_at_fixed_step(df_te, y_te, full_pred)}
        )

        # for obj in ["rep", "attn", "w"]:
        for obj in ["rep", "w"]:
            mdl = fit_ridge_with_pca(df_tr, (y_tr - yhat_base_tr) if target_mode == "residual" else y_tr,
                                    object_type=obj, pca_dim=pca_dim, ridge_alphas=ridge_alphas)
            pred_t = mdl.predict(df_te)
            pred = (yhat_base_te + pred_t) if target_mode == "residual" else pred_t

            results.append(
                {"split": sp.name, "model": f"{obj}_ridge_pca{pca_dim}", "mae": mae(y_te, pred), "mse": mse(y_te, pred),
                 "rankcorr_step": rank_corr_at_fixed_step(df_te, y_te, pred)}
            )

            # Permutation to check sanity
            feat_cols = mdl.feature_cols
            df_tr_perm = permute_features(df_tr, feat_cols, seed=0)
            df_te_perm = permute_features(df_te, feat_cols, seed=1)

            mdl_perm = fit_ridge_with_pca(df_tr_perm, (y_tr - yhat_base_tr) if target_mode == "residual" else y_tr,
                                         object_type=obj, pca_dim=pca_dim, ridge_alphas=ridge_alphas)
            pred_t_perm = mdl_perm.predict(df_te_perm)
            pred_perm = (yhat_base_te + pred_t_perm) if target_mode == "residual" else pred_t_perm

            results.append(
                {"split": sp.name, "model": f"{obj}_PERMUTED_ridge_pca{pca_dim}", "mae": mae(y_te, pred_perm),
                 "mse": mse(y_te, pred_perm), "rankcorr_step": rank_corr_at_fixed_step(df_te, y_te, pred_perm)}
            )

            # Bootstrap CI on abs error
            abs_err = np.abs(y_te - pred)
            ci = bootstrap_ci(abs_err, n_boot=2000, alpha=0.05, seed=0)
            results.append(
                {"split": sp.name, "model": f"{obj}_ridge_pca{pca_dim}_ABSERR_CI", "mae": float(ci.mean),
                 "mse": float("nan"), "rankcorr_step": float("nan"), "ci_lo": float(ci.lo), "ci_hi": float(ci.hi)}
            )

    res_df = pd.DataFrame(results)
    out_csv = str(Path(out_dir) / "exp1_results.csv")
    res_df.to_csv(out_csv, index=False)
    print(f"[OK] wrote {out_csv}")
    print(res_df)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    # prep_manifest
    app = sub.add_parser("prep_manifest")
    app.add_argument("--cache_dir", required=True)
    app.add_argument("--out_dir", required=True)
    app.add_argument("--hf_dataset", default="allenai/c4")
    app.add_argument("--hf_subset", default="en")
    app.add_argument("--hf_split", default="validation")
    app.add_argument("--hf_text_field", default="text")
    app.add_argument("--seq_len", type=int, default=2048)
    app.add_argument("--num_text_docs", type=int, default=20000)

    # run_one
    apo = sub.add_parser("run_one")
    apo.add_argument("--cache_dir", required=True)
    apo.add_argument("--out_dir", required=True)
    apo.add_argument("--model_id", required=True)
    apo.add_argument("--revision", required=False)
    apo.add_argument("--seq_len", type=int, default=2048)
    apo.add_argument("--num_blocks", type=int, default=5000)
    apo.add_argument("--loss_batch_size", type=int, default=1)
    apo.add_argument("--geom_batch_size", type=int, default=1)
    apo.add_argument("--dtype", default="bfloat16")

    # merge_rows
    apm = sub.add_parser("merge_rows")
    apm.add_argument("--out_dir", required=True)

    # fit
    apf = sub.add_parser("fit")
    apf.add_argument("--cache_dir", required=True)
    apf.add_argument("--out_dir", required=True)
    apf.add_argument("--target_mode", default="residual")
    apf.add_argument("--pca_dim", type=int, default=32)
    apf.add_argument("--size_holdout", default="70m,2.8b")
    apf.add_argument("--time_holdout_frac", type=float, default=0.3)

    args = ap.parse_args()
    print(args)
    if args.cmd == "prep_manifest":
        cmd_prep_manifest(args)
    elif args.cmd == "run_one":
        cmd_run_one(args)
    elif args.cmd == "merge_rows":
        cmd_merge_rows(args)
    elif args.cmd == "fit":
        cmd_fit(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
