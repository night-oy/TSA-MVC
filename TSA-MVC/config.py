class _BaseConfig:
    data_path = "./dataset/COIL20.mat"
    max_samples = None
    missing_rate = 0
    ensure_one = True
    seed = 42
    eval_freq = 10

    feature_dim = 256
    encoder_hidden = [1024, 512]

    epsilon = 0.05
    use_perturbation = True
    anchor_mode = "etf"
    fusion_mode = "anchor_wta"

    tau1 = 0.1
    tau2 = 0.1
    alpha = 0.5
    use_topology_smoothing = True

    delta = 0.5
    k_graph = 5
    eta = 0.99
    T_freeze = 50
    T_update = 5
    T_reset = 20
    use_dynamic_graph_refinement = True
    use_partial_reset = True
    graph_reset_until_epoch = 100
    final_graph_freeze_epochs = 50

    lambda1_init = 1.0
    lambda1_decay = 0.5
    T_decay = 30
    lambda2 = 0.1

    xi_min = 0.15
    xi_max = 0.85
    beta = 1.0
    use_reliability_weighting = True

    tau_c = 0.2
    delta_c = 0.2

    use_sinkhorn_style = True
    sinkhorn_iterations = 1
    collapse_start_epoch = 21
    sharpen_temperature = 0.5

    batch_size = 5000
    epochs = 200
    lr = 1e-3
    weight_decay = 1e-4
    device = "cuda:0"


class Config(_BaseConfig):
    data_path = "./dataset/COIL20.mat"


class ConfigSY(_BaseConfig):
    data_path = "./dataset/synthetic3d.mat"
    feature_dim = 5
    encoder_hidden = [128, 64]
    tau2 = 0.8
    k_graph = 10
    tau_c = 0.5
    delta_c = 0.7
    batch_size = 2000


class ConfigHW(_BaseConfig):
    data_path = "./dataset/handwritten.mat"
    feature_dim = 128
    encoder_hidden = [512, 256]
    k_graph = 10
    tau_c = 0.5
    delta_c = 0.7
    batch_size = 2000
