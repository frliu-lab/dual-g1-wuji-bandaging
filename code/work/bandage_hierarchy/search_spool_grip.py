"""Search actuator references with a free spool and an isolated, stationary Wuji wrist."""
from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from concurrent.futures import ThreadPoolExecutor


def search(root, full, state, wrist, actuator_ids):
    scene = ET.Element("mujoco")
    for tag in ("compiler", "option", "default", "asset"):
        for section in root.findall(tag):
            scene.append(deepcopy(section))
    world = ET.SubElement(scene, "worldbody")
    for name in (wrist, "bandage_spool", "pickup_stand_frame"):
        body = deepcopy(root.find(f".//body[@name='{name}']"))
        body.set("pos", " ".join(map(str, state.body(name).xpos)))
        body.set("quat", " ".join(map(str, state.body(name).xquat)))
        world.append(body)
    actuators = ET.SubElement(scene, "actuator")
    names = [full.actuator(a).name for a in actuator_ids]
    for name in names:
        actuators.append(deepcopy(root.find(f"./actuator/*[@name='{name}']")))
    bodies = {b.get("name") for b in world.iter("body")}
    contact = ET.SubElement(scene, "contact")
    for pair in root.findall("./contact/exclude"):
        if {pair.get("body1"), pair.get("body2")} <= bodies:
            contact.append(deepcopy(pair))
    ET.SubElement(scene, "equality").append(deepcopy(root.find("./equality/*[@name='pickup_stand']")))
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mujoco.MjData(model)
    joints = model.actuator_trnid[:, 0]
    initial = np.array([state.joint(model.joint(j).name).qpos[0] for j in joints])
    dt = model.opt.timestep
    warm, stop = round(.25 / dt), round(1.05 / dt)
    center = state.body("bandage_spool").xpos.copy()
    quat = state.body("bandage_spool").xquat.copy()
    def score(reference):
        mujoco.mj_resetData(model, data)
        data.qpos[model.jnt_qposadr[joints]] = initial
        data.ctrl[:] = reference
        peak_error = 0.
        for step in range(0, stop, 5):
            if step >= warm:
                data.eq_active[0] = 0
            mujoco.mj_step(model, data, nstep=min(5, stop-step))
            spool = data.body("bandage_spool")
            error = np.linalg.norm(spool.xpos-center)
            angle = 2*np.arccos(np.clip(abs(spool.xquat @ quat), 0, 1))
            peak_error = max(peak_error, error + .02*angle)
            if error > .02:
                return peak_error + (stop-step)*dt
        return peak_error
    lo, hi = model.actuator_ctrlrange.T
    rng = np.random.default_rng(271)
    best = np.clip(initial, lo, hi)
    base_cost = best_cost = score(best)
    mean = best.copy()
    spread = np.full(len(mean), .26)
    for generation in range(9):
        poses = np.clip(mean + spread*rng.normal(size=(28,len(mean))), lo, hi)
        poses[0] = best
        costs = np.array([score(p) for p in poses])
        elite = poses[np.argsort(costs)[:6]]
        if costs.min() < best_cost:
            best_cost, best = float(costs.min()), elite[0].copy()
        mean = elite.mean(axis=0)
        spread = np.maximum(.035, elite.std(axis=0))
    return best, dict(initial_cost=base_cost, best_cost=best_cost, reference=best.tolist(),
                      actuator_order=names, candidates=253, seed=271)


def refine_loaded(model, state, acts, initial, frozen, robot_velocity, moving, vel, tracks, positions):
    """Evaluate real cloth, moving forearm and spool during the first loaded arc."""
    dt = model.opt.timestep
    warm = round(.25/dt)
    stop = round(.95/dt)
    phase = np.clip((np.arange(stop)*dt-.25)/4., 0., 1.)
    idx = (len(tracks)-1)*phase**2*(3-2*phase)
    row = idx.astype(int)
    frac = (idx-row)[:,None]
    targets = tracks[row]*(1-frac)+tracks[row+1]*frac
    centers = positions[row]*(1-frac)+positions[row+1]*frac
    rates = np.diff(targets, axis=0, prepend=targets[:1])/dt
    fingers = np.asarray([a for a in range(model.nu) if 'wuji_' in model.joint(model.actuator_trnid[a,0]).name])
    q = model.jnt_qposadr[model.actuator_trnid[fingers,0]]
    fixed = state.qpos[frozen].copy()
    def score(ref):
        data = mujoco.MjData(model)
        data.qpos[:] = state.qpos
        data.eq_active[:] = state.eq_active
        spool = data.body("bandage_spool")
        peak = 0.
        for step in range(stop):
            if step == warm:
                data.eq_active[model.equality("pickup_stand").id] = 0
            data.qpos[frozen] = fixed
            data.qpos[moving] = targets[step]
            data.qvel[robot_velocity] = 0
            data.qvel[vel] = rates[step]
            data.ctrl[fingers] = data.qpos[q]
            data.ctrl[acts] = ref
            mujoco.mj_step(model, data)
            error = np.linalg.norm(spool.xpos-centers[step])
            peak = max(peak, error)
            if error > .02:
                return peak + (stop-step)*dt
        return peak
    rng = np.random.default_rng(723)
    lo, hi = model.actuator_ctrlrange[acts].T
    best = initial.copy()
    mean = best.copy()
    trace = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for spread in (.30,.22,.15,.09,.06):
            proposals = np.clip(mean + spread*rng.normal(size=(12,len(mean))),lo,hi)
            proposals[0] = best
            scores = list(pool.map(score,proposals))
            elite = proposals[np.argsort(scores)[:3]]
            best, mean = elite[0].copy(), elite.mean(axis=0)
            trace.append(float(min(scores)))
    return best, dict(cost_by_generation=trace, reference=best.tolist(), candidates=60, seed=723)
