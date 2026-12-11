"""Modal GPU runner for functional symmetry probing, hyperspherical latent merging, and WS-TTA.

Usage:
    modal run --detach src/theta_symmetry/run_modal.py --backbone theta-200M --pairs 0-1,0-2,1-2 --use-amp
    modal run --detach src/theta_symmetry/run_modal.py --backbone theta-1B --pairs 0-1 --use-amp
    modal run --detach src/theta_symmetry/run_modal.py --backbone theta-3B --pairs 0-1 --use-amp
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "theta-symmetry-merging"
CACHE_MOUNT = "/cache"

LOCAL_PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = LOCAL_PKG_DIR.parent.parent
RESULTS_DIR = REPO_ROOT / "results"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name("theta-symmetry-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "wsl-theta>=1.0.2",
        "torch>=2.4",
        "torchvision>=0.19",
        "timm>=1.0.31",
        "transformers>=4.51.0",
        "datasets>=3.0",
        "safetensors>=0.4",
        "huggingface-hub>=0.24",
        "accelerate>=0.34",
        "numpy>=1.26",
        "scipy>=1.13",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "PYTHONPATH": "/root",
        }
    )
    .add_local_dir(str(LOCAL_PKG_DIR), remote_path="/root/theta_symmetry")
)


def _shell_normalize_latents(latents: list[Any], radius: float | None = None) -> list[Any]:
    out = []
    for z in latents:
        zf = z.float()
        r = math.sqrt(zf.shape[-1]) if radius is None else radius
        out.append(zf / zf.norm(dim=-1, keepdim=True).clamp(min=1e-6) * r)
    return out


def _mean_valid_norm(latents: list[Any], windows: list[Any]) -> float:
    import torch

    vals = [
        z[w.mask.any(dim=-1).to(z.device)].float().norm(dim=-1)
        for z, w in zip(latents, windows, strict=True)
    ]
    return round(float(torch.cat(vals).mean().item()), 4)


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=1800,
    volumes={CACHE_MOUNT: cache_vol},
)
def run_suite_remote(
    backbone: str = "theta-200M",
    tasks: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run symmetry probing, cross-basin barrier tests, independent merging, and WS-TTA."""
    import torch
    from theta import WeightSpacePipeline

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from theta_symmetry.cfg import (
        FastDetokenizer,
        decode_tokens_with_cfg,
        weight_reconstruction_metrics,
    )
    from theta_symmetry.symmetries import (
        apply_permutations,
        apply_resnet_positive_scaling,
        average_state_dicts,
        get_perm_specs,
        git_rebasin_weight_matching,
        interpolate_latents_lerp,
        interpolate_latents_slerp,
        interpolate_state_dicts,
        invert_permutations,
        latent_geometry_metrics,
        sample_random_permutations,
        verify_functional_equivalence,
    )
    from theta_symmetry.zoo import (
        ZOO_SPECS,
        evaluate_with_bn_report,
        load_cifar_test_tensors,
        load_cifar_train_subset,
        load_zoo_checkpoint,
        make_zoo_model,
    )

    t0 = time.monotonic()
    tasks = tasks or ["vit_cifar10", "resnet18_cifar10", "resnet18_cifar100"]
    pairs = pairs or [("model_00", "model_01")]

    is_3b = backbone == "theta-3B"
    amp_enabled = bool(use_amp or is_3b)
    prec = "bf16" if amp_enabled else "fp32"
    dtype_kwargs = {"dtype": torch.bfloat16} if is_3b else {}
    pipeline = WeightSpacePipeline.from_pretrained(
        f"weightspacelabs/{backbone}",
        use_amp=amp_enabled,
        **dtype_kwargs,
    ).to("cuda")
    pipeline.model.requires_grad_(False)

    decode_bs = 16 if backbone == "theta-200M" else (8 if backbone == "theta-1B" else 4)
    data_root = Path(CACHE_MOUNT) / "data"
    ckpt_dir = Path(CACHE_MOUNT) / "results" / f"sym_{backbone}_{prec}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    test_sets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    bn_sets: dict[str, torch.Tensor] = {}

    results: dict[str, Any] = {
        "backbone": backbone,
        "use_amp": amp_enabled,
        "pairs": [f"{a}__{b}" for a, b in pairs],
        "tasks": {},
    }

    for task in tasks:
        task_file = ckpt_dir / f"{task}_{len(pairs)}pairs.json"
        if task_file.is_file():
            results["tasks"][task] = json.loads(task_file.read_text())
            continue

        tt0 = time.monotonic()
        spec = ZOO_SPECS[task]
        if spec.dataset not in test_sets:
            test_sets[spec.dataset] = load_cifar_test_tensors(spec.dataset, data_root, device="cuda")
            bn_sets[spec.dataset] = load_cifar_train_subset(spec.dataset, data_root, n_samples=2048, device="cuda")
        x_test, y_test = test_sets[spec.dataset]
        x_train_bn = bn_sets[spec.dataset]
        x_probe = x_test[:32]
        eval_template = make_zoo_model(task).to("cuda")
        perm_specs = get_perm_specs(task)

        needed_mids = sorted({m for p in pairs for m in p} | {"model_00"})
        zoo_sds: dict[str, dict[str, torch.Tensor]] = {}
        zoo_orig_metrics: dict[str, dict[str, Any]] = {}
        zoo_latents: dict[str, list[torch.Tensor]] = {}
        zoo_decoded_metrics: dict[str, dict[str, Any]] = {}

        ref_windows = None
        fast_detok = None

        def encode_sd(sd: dict[str, torch.Tensor]) -> list[torch.Tensor]:
            eval_template.load_state_dict(sd, strict=True)
            return pipeline.encode(eval_template, batch_size=decode_bs).latents

        def decode_and_eval(
            latents: list[torch.Tensor],
            ref_sd: dict[str, torch.Tensor] | None = None,
        ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            assert ref_windows is not None and fast_detok is not None
            toks = decode_tokens_with_cfg(
                pipeline, latents, ref_windows, None, scale=0.0, mode="adaln", batch_size=decode_bs
            )
            sd_out = fast_detok(toks)
            m = evaluate_with_bn_report(eval_template, sd_out, x_test, y_test, x_train_bn=x_train_bn)
            if ref_sd is not None:
                m.update(weight_reconstruction_metrics(sd_out, ref_sd))
            m["mean_latent_norm"] = _mean_valid_norm(latents, ref_windows)
            return sd_out, m

        for mid in needed_mids:
            model_i, _ = load_zoo_checkpoint(task, model_id=mid)
            sd_i = {k: v.detach().cpu() for k, v in model_i.state_dict().items()}
            zoo_sds[mid] = sd_i
            zoo_orig_metrics[mid] = evaluate_with_bn_report(eval_template, sd_i, x_test, y_test)
            if ref_windows is None:
                ref_windows = pipeline.prepare_state(sd_i)
                fast_detok = FastDetokenizer(ref_windows, sd_i)
            zoo_latents[mid] = encode_sd(sd_i)
            _, zoo_decoded_metrics[mid] = decode_and_eval(zoo_latents[mid], ref_sd=sd_i)

        assert ref_windows is not None and fast_detok is not None

        sd0 = zoo_sds["model_00"]
        lat0 = zoo_latents["model_00"]
        exp_a: dict[str, Any] = {
            "identity": {
                "max_logit_diff": 0.0,
                "latent_geom": latent_geometry_metrics(lat0, lat0, ref_windows),
                "decoded": zoo_decoded_metrics["model_00"],
            }
        }
        sym_transforms: list[tuple[str, dict[str, torch.Tensor]]] = [
            ("perm_inner_25", apply_permutations(sd0, perm_specs, sample_random_permutations(perm_specs, 0.25, False, seed=10))),
            ("perm_inner_50", apply_permutations(sd0, perm_specs, sample_random_permutations(perm_specs, 0.50, False, seed=11))),
            ("perm_inner_100", apply_permutations(sd0, perm_specs, sample_random_permutations(perm_specs, 1.00, False, seed=12))),
            ("perm_full_with_residual", apply_permutations(sd0, perm_specs, sample_random_permutations(perm_specs, 1.00, True, seed=13))),
        ]
        if task.startswith("resnet18"):
            for sig in (0.10, 0.25, 0.50, 1.00):
                sym_transforms.append((f"relu_scale_{sig:.2f}", apply_resnet_positive_scaling(sd0, sigma=sig, seed=20)))

        for sym_name, sd_sym in sym_transforms:
            max_diff = verify_functional_equivalence(eval_template, sd0, sd_sym, x_probe, atol=2e-3)
            lat_sym = encode_sd(sd_sym)
            geom = latent_geometry_metrics(lat0, lat_sym, ref_windows)
            _, dec_m = decode_and_eval(lat_sym, ref_sd=sd_sym)
            exp_a[sym_name] = {"max_logit_diff": round(max_diff, 7), "latent_geom": geom, "decoded": dec_m}

        sd0_perm = apply_permutations(sd0, perm_specs, sample_random_permutations(perm_specs, 1.0, True, seed=99))
        verify_functional_equivalence(eval_template, sd0, sd0_perm, x_probe, atol=2e-3)
        lat0_perm = encode_sd(sd0_perm)
        sd0_realigned, _, rebasin_self_diag = git_rebasin_weight_matching(sd0, sd0_perm, perm_specs, max_iter=30, seed=0)
        verify_functional_equivalence(eval_template, sd0, sd0_realigned, x_probe, atol=2e-3)
        lat0_realigned = encode_sd(sd0_realigned)

        exp_b: dict[str, Any] = {
            "rebasin_diag": rebasin_self_diag,
            "unaligned_latent_geom": latent_geometry_metrics(lat0, lat0_perm, ref_windows),
            "realigned_latent_geom": latent_geometry_metrics(lat0, lat0_realigned, ref_windows),
            "midpoint_0.5": {
                "weight_lerp": evaluate_with_bn_report(eval_template, interpolate_state_dicts(sd0, sd0_perm, 0.5), x_test, y_test, x_train_bn=x_train_bn),
                "rebasin_weight_lerp": evaluate_with_bn_report(eval_template, interpolate_state_dicts(sd0, sd0_realigned, 0.5), x_test, y_test, x_train_bn=x_train_bn),
            },
        }
        for mname, lat_mid in [
            ("latent_lerp", interpolate_latents_lerp(lat0, lat0_perm, 0.5)),
            ("latent_slerp", interpolate_latents_slerp(lat0, lat0_perm, 0.5)),
            ("latent_shell_lerp", _shell_normalize_latents(interpolate_latents_lerp(lat0, lat0_perm, 0.5))),
            ("rebasin_latent_lerp", interpolate_latents_lerp(lat0, lat0_realigned, 0.5)),
            ("rebasin_latent_slerp", interpolate_latents_slerp(lat0, lat0_realigned, 0.5)),
        ]:
            _, exp_b["midpoint_0.5"][mname] = decode_and_eval(lat_mid)

        exp_c: dict[str, Any] = {}
        for p_idx, (mid_a, mid_b) in enumerate(pairs):
            pair_key = f"{mid_a}__{mid_b}"
            sd_a, sd_b = zoo_sds[mid_a], zoo_sds[mid_b]
            lat_a, lat_b = zoo_latents[mid_a], zoo_latents[mid_b]
            sd_b_aligned, _, rebasin_diag = git_rebasin_weight_matching(sd_a, sd_b, perm_specs, max_iter=30, seed=p_idx)
            verify_functional_equivalence(eval_template, sd_b, sd_b_aligned, x_probe, atol=2e-3)
            lat_b_aligned = encode_sd(sd_b_aligned)
            _, dec_b_aligned = decode_and_eval(lat_b_aligned, ref_sd=sd_b_aligned)

            lams = [0.0, 0.25, 0.5, 0.75, 1.0] if p_idx == 0 else [0.0, 0.5, 1.0]
            methods: dict[str, dict[str, Any]] = {
                k: {}
                for k in (
                    "weight_lerp",
                    "rebasin_weight_lerp",
                    "latent_lerp",
                    "latent_slerp",
                    "latent_shell_lerp",
                    "rebasin_latent_lerp",
                    "rebasin_latent_slerp",
                    "rebasin_latent_shell_lerp",
                )
            }
            for lam in lams:
                lk = str(lam)
                if lam == 0.0:
                    methods["weight_lerp"][lk] = zoo_orig_metrics[mid_a]
                    methods["rebasin_weight_lerp"][lk] = zoo_orig_metrics[mid_a]
                    for mk in ("latent_lerp", "latent_slerp", "latent_shell_lerp", "rebasin_latent_lerp", "rebasin_latent_slerp", "rebasin_latent_shell_lerp"):
                        methods[mk][lk] = zoo_decoded_metrics[mid_a]
                    continue
                if lam == 1.0:
                    methods["weight_lerp"][lk] = zoo_orig_metrics[mid_b]
                    methods["rebasin_weight_lerp"][lk] = zoo_orig_metrics[mid_b]
                    for mk in ("latent_lerp", "latent_slerp", "latent_shell_lerp"):
                        methods[mk][lk] = zoo_decoded_metrics[mid_b]
                    for mk in ("rebasin_latent_lerp", "rebasin_latent_slerp", "rebasin_latent_shell_lerp"):
                        methods[mk][lk] = dec_b_aligned
                    continue
                methods["weight_lerp"][lk] = evaluate_with_bn_report(eval_template, interpolate_state_dicts(sd_a, sd_b, lam), x_test, y_test, x_train_bn=x_train_bn)
                methods["rebasin_weight_lerp"][lk] = evaluate_with_bn_report(eval_template, interpolate_state_dicts(sd_a, sd_b_aligned, lam), x_test, y_test, x_train_bn=x_train_bn)
                lat_u_lerp = interpolate_latents_lerp(lat_a, lat_b, lam)
                _, methods["latent_lerp"][lk] = decode_and_eval(lat_u_lerp)
                _, methods["latent_slerp"][lk] = decode_and_eval(interpolate_latents_slerp(lat_a, lat_b, lam))
                _, methods["latent_shell_lerp"][lk] = decode_and_eval(_shell_normalize_latents(lat_u_lerp))
                lat_r_lerp = interpolate_latents_lerp(lat_a, lat_b_aligned, lam)
                _, methods["rebasin_latent_lerp"][lk] = decode_and_eval(lat_r_lerp)
                _, methods["rebasin_latent_slerp"][lk] = decode_and_eval(interpolate_latents_slerp(lat_a, lat_b_aligned, lam))
                _, methods["rebasin_latent_shell_lerp"][lk] = decode_and_eval(_shell_normalize_latents(lat_r_lerp))

            exp_c[pair_key] = {
                "rebasin_diag": rebasin_diag,
                "unaligned_latent_geom": latent_geometry_metrics(lat_a, lat_b, ref_windows),
                "realigned_latent_geom": latent_geometry_metrics(lat_a, lat_b_aligned, ref_windows),
                "methods": methods,
            }

        sd0_dec, _ = decode_and_eval(lat0, ref_sd=sd0)
        tta_sds = [sd0_dec]
        tta_per_draw = [zoo_decoded_metrics["model_00"]]
        for draw_idx in range(1, 8):
            perms_k = sample_random_permutations(perm_specs, fraction=1.0, include_residual=False, seed=100 + draw_idx)
            inv_k = invert_permutations(perms_k)
            sd_perm_k = apply_permutations(sd0, perm_specs, perms_k)
            lat_k = encode_sd(sd_perm_k)
            sd_dec_k, dec_m_k = decode_and_eval(lat_k, ref_sd=sd_perm_k)
            tta_sds.append(apply_permutations(sd_dec_k, perm_specs, inv_k))
            tta_per_draw.append(dec_m_k)

        exp_d_tta: dict[str, Any] = {
            "individual_draws_top1": [round(m.get("top1_bn_recal", m["top1"]), 3) for m in tta_per_draw],
            "k_ensemble": {},
        }
        for k_val in (1, 2, 4, 8):
            avg_sd = average_state_dicts(tta_sds[:k_val])
            exp_d_tta["k_ensemble"][str(k_val)] = {
                **evaluate_with_bn_report(eval_template, avg_sd, x_test, y_test, x_train_bn=x_train_bn),
                **weight_reconstruction_metrics(avg_sd, sd0),
            }

        task_out = {
            "orig_metrics": zoo_orig_metrics,
            "decoded_metrics": zoo_decoded_metrics,
            "exp_a_symmetry": exp_a,
            "exp_b_same_func_barrier": exp_b,
            "exp_c_merging": exp_c,
            "exp_d_ws_tta": exp_d_tta,
            "task_elapsed_sec": round(time.monotonic() - tt0, 2),
        }
        results["tasks"][task] = task_out
        task_file.write_text(json.dumps(task_out))
        cache_vol.commit()

    results["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return results


@app.local_entrypoint()
def main(
    backbone: str = "theta-200M",
    tasks: str = "vit_cifar10,resnet18_cifar10,resnet18_cifar100",
    pairs: str = "0-1",
    use_amp: bool = True,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    pair_list = []
    for p in pairs.split(","):
        a, b = p.strip().split("-")
        pair_list.append((f"model_{int(a):02d}", f"model_{int(b):02d}"))

    out = run_suite_remote.remote(backbone=backbone, tasks=task_list, pairs=pair_list, use_amp=use_amp)
    prec = "bf16" if (use_amp or backbone == "theta-3B") else "fp32"
    out_file = RESULTS_DIR / f"sym_merge_{backbone}_{prec}.json"
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved results to {out_file}")
