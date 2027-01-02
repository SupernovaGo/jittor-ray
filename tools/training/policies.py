"""Expected trainable policies from each official multi-module example."""

TARGETS = {
    "custom_progress_reporter": {"policy1", "policy2", "policy3"},
    "intrinsic_curiosity_model_based_curiosity": {"default_policy", "_intrinsic_curiosity_model"},
    "pretraining_single_agent_training_multi_agent": {"p0", "p1"},
    "self_play_with_open_spiel": {"main"},
    "agents_act_in_sequence": {"player1", "player2"},
    "multi_agent_cartpole": {"p0", "p1"},
    "custom_heuristic_policy": {"learnable_policy"},
    "pettingzoo_independent_learning": {"pursuer_0", "pursuer_1"},
    "pettingzoo_parameter_sharing": {"p0"},
    "hierarchical_training": {
        "high_level_policy",
        "low_level_policy_0",
        "low_level_policy_1",
        "low_level_policy_2",
    },
}
