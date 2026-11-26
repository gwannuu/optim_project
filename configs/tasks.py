"""Task-specific settings. Algorithm hyperparameters follow Table 6 of the FQL paper (Park et al., 2025)."""

TASKS = {
    'cube-single': dict(
        env_name='cube-single-play-singletask-v0',
        iql=dict(alpha=1.0),
        rebrac=dict(alpha_actor=1.0, alpha_critic=0.0),
    ),
    'antmaze-large': dict(
        env_name='antmaze-large-navigate-singletask-v0',
        iql=dict(alpha=10.0),
        rebrac=dict(alpha_actor=0.003, alpha_critic=0.01),
    ),
    'scene': dict(
        env_name='scene-play-singletask-v0',
        iql=dict(alpha=10.0),
        rebrac=dict(alpha_actor=0.1, alpha_critic=0.01),
    ),
}
