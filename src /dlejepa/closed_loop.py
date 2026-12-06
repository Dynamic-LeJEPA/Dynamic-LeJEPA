"""Execute action sequences in robosuite/DexMimicGen from recorded simulator states."""
import json

import h5py
import numpy as np


class Sim:
    def __init__(self, hdf5_path):
        import robosuite
        import dexmimicgen  # noqa: F401  (registers TwoArm* environments)
        self.f = h5py.File(hdf5_path, "r")
        data = self.f["data"]
        assert "env_args" in data.attrs, "HDF5 has no env_args: re-download the original DexMimicGen file"
        self.keys = sorted([k for k in data if k.startswith("demo")], key=lambda k: int(k.split("_")[-1]))
        assert "states" in data[self.keys[0]], "HDF5 has no simulator states: use the original file"
        meta = json.loads(data.attrs["env_args"])
        kw = dict(meta["env_kwargs"])
        kw.pop("env_name", None)
        kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                  ignore_done=True, reward_shaping=False)
        print("dataset env_version:", meta.get("env_version"), "| robosuite:", robosuite.__version__)
        while True:
            try:
                self.env = robosuite.make(meta["env_name"], **kw)
                break
            except TypeError as e:
                bad = str(e).split("unexpected keyword argument ")[-1].strip("'")
                if "unexpected keyword argument" not in str(e) or bad not in kw:
                    raise
                print("dropping env argument not supported by this simulator version:", bad, "=", kw.pop(bad))
        self.demo = None

    def reset_to(self, d, t):
        """Controller internals (nullspace posture) are initialised at the episode's first state,
        then the recorded state t is loaded and only the controller goals are reset. A plain
        reset at state t loses the posture reference and replay drifts by centimetres."""
        ep = self.f["data"][self.keys[d]]
        if self.demo != d:
            self.env.reset()
            self.env.reset_from_xml_string(self.env.edit_model_xml(ep.attrs["model_file"]))
            self.demo = d
        self.env.sim.reset()
        self.env.sim.set_state_from_flattened(ep["states"][0])
        self.env.sim.forward()
        for robot in self.env.robots:
            robot.composite_controller.update_state()
            robot.composite_controller.reset()
        self.env.sim.set_state_from_flattened(ep["states"][t])
        self.env.sim.forward()
        for robot in self.env.robots:
            robot.composite_controller.update_state()
            for c in robot.composite_controller.part_controllers.values():
                if "force" in c.update.__code__.co_varnames:
                    c.update(force=True)
                else:
                    c.update()
                c.reset_goal()

    def eef(self):
        o = self.env._get_observations(force_update=True)
        return np.concatenate([o["robot0_eef_pos"], o["robot1_eef_pos"]])

    def rollout(self, bundle, d, t0, actions):
        s = int(bundle.DEMO_START[d])
        self.reset_to(d, t0 - s)
        start = self.eef()
        success = False
        for a in actions:
            self.env.step(np.asarray(a, dtype=np.float64))
            success = success or bool(self.env._check_success())
        end = self.eef()
        goal = bundle.PROP[t0 + len(actions)][bundle.EEF_IDX]

        def err(p):  # mean over the two arms of the Euclidean error, metres
            return float(np.linalg.norm((p - goal).reshape(2, 3), axis=1).mean())
        return {"sim_err_m": err(end), "start_err_m": err(start),
                "hit_2cm": float(err(end) < 0.02), "success_seen": float(success)}
