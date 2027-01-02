"""Additional contracts for learners outside the standard PPO training loop."""

import numpy as np

from tools.fashion_parity import ATOL, RTOL, require


def ccppo(x, rows):
    names = set(x["parameters"])
    inactive = set(x["inactive"])
    require(all(n.startswith("model._value_branch") for n in inactive), "Unexpected inactive layer")
    require(set(x["placement"].values()) == {"cpu"} and x["spec"]["algo"] == "ccppo", "CPU CCPPO")
    for i, row in enumerate(rows):
        require(set(row) == set(rows[0]) == set(x["placement"]), "Field coverage")
        require(np.allclose(row["value"], row["target/vf_preds"], atol=ATOL, rtol=RTOL), "Central prediction")
        require(
            np.allclose(
                row["value"] + row["target/advantages"], row["target/value_targets"], atol=ATOL, rtol=RTOL
            ),
            "Advantages",
        )
        for k, v in row.items():
            require(np.isfinite(v).all(), "Finite " + k)
        require(np.any(row["input_grad/obs"]), "Policy input gradient")
        clipped = (row["value"] - row["target/value_targets"]) ** 2 > 10.0
        require(np.all(clipped) if i == 2 else not np.any(clipped), "Clipping coverage")
        require(bool(np.any(row["input_grad/opponent_obs"])) == (i < 2), "Opponent gradient vs clipping")
        require(
            any(np.any(row["gradient/" + n]) for n in names if n.startswith("central_vf.")) == (i < 2),
            "Central gradient vs clipping",
        )
        require({k[9:] for k in row if k.startswith("gradient/")} == names - inactive, "Gradient set")
        for n in names:
            if i:
                require(np.array_equal(rows[i - 1]["updated/" + n], row["parameter/" + n]), "Continuity")
            if n in inactive:
                require(np.array_equal(row["parameter/" + n], row["updated/" + n]), "Inactive update")
        for prefix in ("model.", "central_vf."):
            require(
                any(
                    np.any(row["parameter/" + n] != row["updated/" + n])
                    for n in names
                    if n.startswith(prefix)
                ),
                "Missing update",
            )


def cql(x, rows):
    names = set(x["parameters"])
    require(x["spec"]["algo"] == "cql" and x["spec"]["batch"] == 256, "CQL")
    for i, row in enumerate(rows):
        require(set(row) == set(x["placement"]), "Field coverage")
        for k, v in row.items():
            require(v.size and np.isfinite(v).all(), "Tensor " + k)
            if not k.startswith("batch/"):
                require(v.dtype == np.float32, "Precision " + k)
            if k.startswith("target/") and i:
                require(np.array_equal(rows[i - 1]["target_after/" + k[7:]], v), "Target continuity")
        for s in ("obs", "actions"):
            require(np.any(row["input_grad/" + s]), "No input gradient")
        require(len([k for k in row if k.startswith("loss/")]) == 4, "Losses")
        require({k[9:] for k in row if k.startswith("gradient/")} == names - set(x["inactive"]), "Gradients")
        for n in names:
            if n in x["inactive"]:
                require(np.array_equal(row["parameter/" + n], row["updated/" + n]), "Inactive")
            if i:
                require(np.array_equal(rows[i - 1]["updated/" + n], row["parameter/" + n]), "Continuity")
        require(any(np.any(row["updated/" + n] != row["parameter/" + n]) for n in names), "No update")


def bc_ppo(x, rows):
    names = set(x["parameters"])
    require(x["spec"]["algo"] == "bc_ppo" and x["module"] == ["MyBCModel", "MyPPOModel"], "Official BC/PPO")
    require(x["restored"] == 8 and len(names) == 20, "Transfer coverage")
    for i, row in enumerate(rows):
        require(set(row) == set(x["placement"]), "Field coverage")
        for k, v in row.items():
            require(v.size and np.isfinite(v).all(), "Tensor " + k)
            if not k.startswith("batch/"):
                require(v.dtype == np.dtype(x["spec"]["dtype"]), "Precision " + k)
        for s in ("bc", "ppo"):
            require(np.any(row["input_grad/" + s]), "No input gradient")
            require(
                any(
                    np.any(row["parameter/" + n] != row["updated/" + n])
                    for n in names
                    if n.startswith(s + "/")
                ),
                "No update",
            )
        require({k[9:] for k in row if k.startswith("gradient/")} == names, "Gradients")
        for n in names:
            if i:
                require(np.array_equal(rows[i - 1]["updated/" + n], row["parameter/" + n]), "Continuity")
            if n.startswith("bc/"):
                require(
                    np.array_equal(
                        rows[-1]["updated/" + n].astype(np.float32).astype(np.float64),
                        rows[0]["parameter/ppo/" + n[3:]],
                    ),
                    "Transfer",
                )
    require(not np.any(rows[0]["value/ppo"]) and np.any(rows[2]["value/ppo"]), "Value branch")


def appo(x, rows):
    names = set(x["parameters"])
    require(x["spec"]["algo"] == "appo" and x["dequeued"] == [63] * 3, "APPO")
    for i, row in enumerate(rows):
        require(set(row) == set(x["placement"]), "Field coverage")
        for k, v in row.items():
            require(v.size and np.isfinite(v).all(), "Tensor " + k)
            if not k.startswith("batch/"):
                require(v.dtype == np.float32, "Precision " + k)
        require(np.array_equal(row["batch/rewards"], [2.0] * 63 + [0.0]), "Rewards")
        require(np.array_equal(row["target_logits"], rows[0]["target_logits"]), "Target changed")
        require(np.any(row["input_grad/obs"]), "Input gradient")
        require({k[9:] for k in row if k.startswith("gradient/")} == names, "Gradients")
        for n in names:
            if i:
                require(np.array_equal(rows[i - 1]["updated/" + n], row["parameter/" + n]), "Continuity")
        require(any(np.any(row["updated/" + n] != row["parameter/" + n]) for n in names), "No update")


def maml(x, rows):
    names = set(x["parameters"])
    require(set(x["placement"].values()) == {"cpu"} and x["spec"]["algo"] == "maml", "CPU MAML")
    for i, row in enumerate(rows):
        require(set(row) == set(rows[0]) == set(x["placement"]), "Field or device coverage")
        for tag in ["inner", "outer"]:
            for field in ("batch/", "input_grad/", "output/"):
                require(row[field + tag].shape == (5, 1), "Batch shape")
            mse = np.mean((row["output/" + tag] - row["batch/" + tag + "_target"]) ** 2)
            require(np.allclose(mse, row["loss/" + tag], atol=ATOL, rtol=RTOL), "MSE")
            require(np.any(row["input_grad/" + tag]), "Missing meta input gradients")
        for k, v in row.items():
            require(np.isfinite(v).all() and v.dtype == np.float32, "Dtype or finite " + k)
        for prefix in ("gradient", "inner_grad", "parameter", "adapted", "updated"):
            require(
                {k.split("/", 1)[1] for k in row if k.startswith(prefix + "/")} == names, "Parameter coverage"
            )
        for n in names:
            v = row["parameter/" + n]
            require(
                np.allclose(v - 0.01 * row["inner_grad/" + n], row["adapted/" + n], atol=ATOL, rtol=RTOL),
                "Inner update",
            )
            if i:
                require(np.array_equal(rows[i - 1]["updated/" + n], v), "Discontinuity")
        require(any(np.any(row["updated/" + n] != row["parameter/" + n]) for n in names), "No outer update")


CHECKS = {"ccppo": ccppo, "cql": cql, "bc_ppo": bc_ppo, "appo": appo, "maml": maml}
