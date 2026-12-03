import argparse
import json

import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset

from config import Config, ConfigHW, ConfigSY
from losses.bal_loss import balance_loss
from losses.col_loss import collaborative_collapse_loss
from losses.con_loss import contrastive_neighbor_loss
from models.encoders import MultiViewEncoder
from models.etf import ETFPerturbation
from models.graph import WCGManager
from models.navigator import TopologicalNavigator
from utils.adaptive_fusion import adaptive_fusion
from utils.loader_ext import load_evaluation_labels, prepare_data
from utils.metrics import ari, cluster_accuracy, nmi
from utils.scheduler import DynamicScheduler


def get_config(dataset_name):
    dataset_name = dataset_name.lower()
    if dataset_name == "coil20":
        return Config()
    if dataset_name == "synthetic3d":
        return ConfigSY()
    if dataset_name == "handwritten":
        return ConfigHW()
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def _should_enable_collapse(config, epoch: int) -> bool:
    return epoch >= getattr(config, "collapse_start_epoch", 21)


def _should_update_graph(config, epoch: int) -> bool:
    if not getattr(config, "use_dynamic_graph_refinement", True):
        return False
    final_freeze = getattr(config, "final_graph_freeze_epochs", 50)
    return config.T_freeze < epoch <= (config.epochs - final_freeze) and epoch % config.T_update == 0


def _should_reset_graph(config, epoch: int) -> bool:
    if not getattr(config, "use_dynamic_graph_refinement", True):
        return False
    if not getattr(config, "use_partial_reset", True):
        return False
    reset_until = getattr(config, "graph_reset_until_epoch", 100)
    return epoch % config.T_reset == 0 and epoch <= reset_until


def _collect_wta_diagnostics(encoder, views, M, config, device):
    encoder.eval()
    dataset = TensorDataset(*views, torch.arange(views[0].size(0), device=views[0].device))
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    per_view_selection = torch.zeros(len(views), dtype=torch.float64, device=device)
    per_view_weight = torch.zeros(len(views), dtype=torch.float64, device=device)
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            *batch_views, _ = batch
            batch_views = [v.to(device) for v in batch_views]
            Z_list = encoder(batch_views)
            _, weights = adaptive_fusion(
                Z_list,
                M,
                fusion_mode=getattr(config, "fusion_mode", "anchor_wta"),
                return_weights=True,
            )
            weights = weights.squeeze(-1)  # (V, B)
            winners = weights.argmax(dim=0)
            batch_size = winners.numel()
            total_samples += batch_size
            for view_idx in range(len(views)):
                per_view_selection[view_idx] += (winners == view_idx).sum()
                per_view_weight[view_idx] += weights[view_idx].sum()

    if total_samples == 0:
        return {
            "selection_rates": [0.0 for _ in views],
            "weight_masses": [0.0 for _ in views],
        }

    selection_rates = (per_view_selection / total_samples).detach().cpu().tolist()
    weight_masses = (per_view_weight / total_samples).detach().cpu().tolist()
    return {
        "selection_rates": [float(v) for v in selection_rates],
        "weight_masses": [float(v) for v in weight_masses],
    }


def _recompute_final_fused_representations(encoder, views, M, config, device):
    """Evaluate every sample with the final encoder parameters before inference."""
    encoder.eval()
    n_samples = views[0].size(0)
    dataset = TensorDataset(*views, torch.arange(n_samples, device=views[0].device))
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    final_Z = torch.empty(n_samples, config.feature_dim, device=device)

    with torch.no_grad():
        for batch in loader:
            *batch_views, batch_indices = batch
            batch_views = [view.to(device) for view in batch_views]
            batch_indices = batch_indices.to(device)
            Z_list = encoder(batch_views)
            Z_fused = adaptive_fusion(
                Z_list,
                M,
                fusion_mode=getattr(config, "fusion_mode", "anchor_wta"),
            )
            final_Z[batch_indices] = Z_fused

    return final_Z


def _predict_labels(global_Z, M, mode: str, seed: int, num_classes: int):
    mode = mode.lower()
    if mode == "nearest_anchor":
        return (global_Z @ M).argmax(dim=1)
    if mode == "kmeans":
        km = KMeans(n_clusters=num_classes, random_state=seed, n_init=20)
        pred_np = km.fit_predict(global_Z.detach().cpu().numpy())
        return torch.as_tensor(pred_np, device=global_Z.device, dtype=torch.long)
    raise ValueError(f"Unsupported clustering mode: {mode}")


def train(dataset_name="coil20", seed=None, config_obj=None):
    config = config_obj if config_obj is not None else get_config(dataset_name)
    if seed is not None:
        config.seed = seed
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    print("Loading data from:", config.data_path)
    X_tensors, _, K, evaluation_context = prepare_data(config)

    N = X_tensors[0].size(0)
    V = len(X_tensors)
    config.num_views = V
    config.num_classes = K
    if config.feature_dim < K:
        raise ValueError(f"feature_dim ({config.feature_dim}) must be >= num_classes ({K})")

    views = [X.to(device) for X in X_tensors]
    indices = torch.arange(N)
    dataset = TensorDataset(*views, indices)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    print(f"Data loaded: {N} samples, {V} views, {K} classes")

    config.view_dims = [X.shape[1] for X in views]
    encoder = MultiViewEncoder(
        config.view_dims,
        config.encoder_hidden,
        config.feature_dim,
    ).to(device)

    anchor_bank = ETFPerturbation(
        config.num_classes,
        config.feature_dim,
        epsilon=config.epsilon,
        use_perturbation=config.use_perturbation,
        seed=config.seed,
        mode=getattr(config, "anchor_mode", "etf"),
    ).to(device)
    M = anchor_bank.M
    navigator = TopologicalNavigator(config)

    print("Building raw-feature initialized weak consensus graph...")
    raw_Z_views = [F.normalize(X, p=2, dim=1) for X in views]
    wcg_manager = WCGManager(N, config.num_classes, config)
    wcg_manager.build_initial_graph(raw_Z_views)
    if wcg_manager.A_raw is not None:
        wcg_manager.A_raw = wcg_manager.A_raw.to(device)

    global_Z = torch.zeros(N, config.feature_dim, device=device)

    optimizer = optim.Adam(encoder.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=1e-5,
    )
    scheduler = DynamicScheduler(config)

    final_clustering_mode = getattr(config, "final_clustering_mode", "nearest_anchor")
    use_collapse_loss = bool(getattr(config, "use_collapse_loss", True))
    use_balance_regularization = bool(getattr(config, "use_balance_regularization", True))
    report_aux_kmeans_eval = bool(getattr(config, "report_aux_kmeans_eval", False))

    for epoch in range(1, config.epochs + 1):
        encoder.train()
        total_loss = 0.0
        total_col = 0.0
        total_con = 0.0
        total_bal = 0.0

        lambda1 = scheduler.get_lambda1(epoch)
        xi_t = scheduler.get_xi(epoch)

        for batch in dataloader:
            *batch_views, batch_indices = batch
            batch_views = [v.to(device) for v in batch_views]
            batch_indices = batch_indices.to(device)

            Z_list = encoder(batch_views)
            Z_fused = adaptive_fusion(
                Z_list,
                M,
                fusion_mode=getattr(config, "fusion_mode", "anchor_wta"),
            )
            global_Z[batch_indices] = Z_fused.detach()

            S_sub = wcg_manager.S[batch_indices][:, batch_indices]
            S_sub = S_sub + torch.eye(S_sub.size(0), device=device)
            S_sub_norm = S_sub / S_sub.sum(dim=1, keepdim=True).clamp(min=1e-8)

            p, q = navigator(Z_fused, M, S_sub_norm)
            weights = navigator.compute_sample_weights(p, q, xi_t)
            if not getattr(config, "use_reliability_weighting", True):
                weights = torch.ones_like(weights)
            loss_con = contrastive_neighbor_loss(Z_fused, S_sub, config.tau_c)
            if use_collapse_loss:
                loss_col = collaborative_collapse_loss(
                    Z_fused,
                    M,
                    p.detach(),
                    weights,
                    config.tau2,
                    use_sinkhorn_style=getattr(config, "use_sinkhorn_style", True),
                    sinkhorn_iterations=getattr(config, "sinkhorn_iterations", 1),
                    sharpen_temperature=getattr(config, "sharpen_temperature", 0.5),
                )
                col_weight = 1.0 if _should_enable_collapse(config, epoch) else 0.0
            else:
                loss_col = torch.zeros((), device=device, dtype=Z_fused.dtype)
                col_weight = 0.0

            if use_balance_regularization:
                loss_bal = balance_loss(p)
                bal_weight = float(config.lambda2)
            else:
                loss_bal = torch.zeros((), device=device, dtype=Z_fused.dtype)
                bal_weight = 0.0

            loss = (col_weight * loss_col) + (lambda1 * loss_con) + (bal_weight * loss_bal)

            if not use_collapse_loss and float(loss_col.detach().item()) != 0.0:
                raise RuntimeError("use_collapse_loss=False but loss_col is non-zero.")
            if not use_balance_regularization and float(loss_bal.detach().item()) != 0.0:
                raise RuntimeError("use_balance_regularization=False but loss_bal is non-zero.")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_col += loss_col.item()
            total_con += loss_con.item()
            total_bal += loss_bal.item()

        num_batches = len(dataloader)
        avg_loss = total_loss / num_batches
        avg_col = total_col / num_batches
        avg_con = total_con / num_batches
        avg_bal = total_bal / num_batches

        if _should_update_graph(config, epoch):
            with torch.no_grad():
                encoder.eval()
                P_all = F.softmax(global_Z @ M / config.tau2, dim=1)
                Sim_P = P_all @ P_all.T

                Z_norm = F.normalize(global_Z, p=2, dim=1)
                Sim_Z = Z_norm @ Z_norm.T

                Sim_Fusion = (Sim_P * Sim_Z).clamp(min=0.0) ** 2
                k = min(config.k_graph, N - 1)
                vals, indices = torch.topk(Sim_Fusion, k=k, dim=1)
                S_new = torch.zeros_like(Sim_Fusion)
                S_new.scatter_(1, indices, vals)
                S_new = (S_new + S_new.T) / 2.0
                wcg_manager.S = config.eta * wcg_manager.S + (1 - config.eta) * S_new
            encoder.train()

        if _should_reset_graph(config, epoch):
            wcg_manager.reset_partial()

        lr_scheduler.step()

        if epoch % 10 == 0:
            print(
                f"Ep {epoch:3d} | Tot: {avg_loss:.4f} "
                f"(Col: {avg_col:.4f}, Con: {avg_con:.4f}, Bal: {avg_bal:.4f}) | "
                f"lambda1: {lambda1:.2f} | xi: {xi_t:.2f}"
            )

    # The training cache mixes pre-update batch representations. Recompute a
    # consistent final representation snapshot for all inference and metrics.
    global_Z = _recompute_final_fused_representations(encoder, views, M, config, device)

    final_acc = None
    final_nmi = None
    final_ari = None
    full_kmeans_acc = None
    full_kmeans_nmi = None
    full_kmeans_ari = None
    labels = load_evaluation_labels(evaluation_context, device)
    encoder.eval()
    with torch.no_grad():
        pred = _predict_labels(
            global_Z,
            M,
            final_clustering_mode,
            int(config.seed),
            int(config.num_classes),
        )
        final_acc = cluster_accuracy(labels.cpu().numpy(), pred.cpu().numpy())
        final_nmi = nmi(labels.cpu().numpy(), pred.cpu().numpy())
        final_ari = ari(labels.cpu().numpy(), pred.cpu().numpy())
        if report_aux_kmeans_eval:
            kmeans_pred = _predict_labels(
                global_Z,
                M,
                "kmeans",
                int(config.seed),
                int(config.num_classes),
            )
            full_kmeans_acc = cluster_accuracy(labels.cpu().numpy(), kmeans_pred.cpu().numpy())
            full_kmeans_nmi = nmi(labels.cpu().numpy(), kmeans_pred.cpu().numpy())
            full_kmeans_ari = ari(labels.cpu().numpy(), kmeans_pred.cpu().numpy())
    print(f"\nFinal Results | ACC: {final_acc:.4f}, NMI: {final_nmi:.4f}, ARI: {final_ari:.4f}")

    results = {
        "dataset": dataset_name,
        "seed": int(config.seed),
        "final_representation_recomputed": True,
        "evaluation_loaded_after_training": True,
    }
    results["final_acc"] = float(final_acc)
    results["final_nmi"] = float(final_nmi)
    results["final_ari"] = float(final_ari)
    results["use_collapse_loss"] = bool(use_collapse_loss)
    results["use_balance_regularization"] = bool(use_balance_regularization)
    results["final_clustering_mode"] = str(final_clustering_mode)
    if report_aux_kmeans_eval:
        results["full_kmeans_eval_acc"] = float(full_kmeans_acc)
        results["full_kmeans_eval_nmi"] = float(full_kmeans_nmi)
        results["full_kmeans_eval_ari"] = float(full_kmeans_ari)
    if getattr(config, "report_wta_stats", False):
        diagnostics = _collect_wta_diagnostics(encoder, views, M, config, device)
        results["wta_selection_rates"] = diagnostics["selection_rates"]
        results["wta_weight_masses"] = diagnostics["weight_masses"]
        noisy_view_idx = getattr(config, "noisy_view_idx", None)
        if noisy_view_idx is not None and 0 <= noisy_view_idx < len(diagnostics["selection_rates"]):
            results["noisy_view_idx"] = int(noisy_view_idx)
            results["noisy_view_selection_rate"] = float(diagnostics["selection_rates"][noisy_view_idx])
            results["noisy_view_weight_mass"] = float(diagnostics["weight_masses"][noisy_view_idx])
    print("FINAL_METRICS " + json.dumps(results, sort_keys=True))

    return encoder, anchor_bank, wcg_manager, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="coil20", choices=["coil20", "synthetic3d", "handwritten"])
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    train(dataset_name=args.dataset, seed=args.seed)
