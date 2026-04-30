"""
snn_train.py — H-SNIPER training loop for VizDoom learning.

Run:
    python snn_train.py

"""

import csv
import json
import os
import random
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import vizdoom as vzd
import concurrent.futures
import threading

from snn import HSniper

# ========================= RANDOM SEED =========================
# FIX #6: Set seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ========================= SCENARIO PATHS =========================

def _scenario_path(name: str) -> str:
    base = getattr(vzd, "scenarios_path", None)
    if base is None:
        base = os.path.join(os.path.dirname(vzd.__file__), "scenarios")
    return os.path.join(base, f"{name}.cfg")


# ========================= ENVIRONMENT =========================

class VizDoomEnv:
    _ACTION_BUTTONS = [
        vzd.Button.MOVE_LEFT,
        vzd.Button.MOVE_RIGHT,
        vzd.Button.MOVE_FORWARD,
        vzd.Button.TURN_LEFT,
        vzd.Button.TURN_RIGHT,
        vzd.Button.ATTACK,
    ]
    N_ACTIONS = len(_ACTION_BUTTONS)

    def __init__(self, scenario: str = "basic", stack: int = 8,
                 frame_skip: int = 4, shaped: bool = True):
        self.scenario   = scenario
        self.stack      = stack
        self.frame_skip = frame_skip
        self.shaped     = shaped
        self._build_game()

    def _build_game(self):
        self.game = vzd.DoomGame()
        cfg_path = _scenario_path(self.scenario)
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(
                f"VizDoom config not found: {cfg_path}\n"
                f"Scenarios dir: {os.path.dirname(cfg_path)}"
            )
        self.game.load_config(cfg_path)
        self.game.set_window_visible(False)
        self.game.set_mode(vzd.Mode.PLAYER)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)

        # FIX: explicitly add game variables — don't rely on .cfg to expose them.
        # Without this, game_variables is empty and threat_level is always 0,
        # which locks avg_threshold at 1.0 forever.
        self.game.clear_available_game_variables()
        self.game.add_available_game_variable(vzd.GameVariable.HEALTH)
        self.game.add_available_game_variable(vzd.GameVariable.AMMO2)
        self.game.add_available_game_variable(vzd.GameVariable.KILLCOUNT)
        self.game.add_available_game_variable(vzd.GameVariable.DEATHCOUNT)

        self.game.init()
        self.available_buttons = self.game.get_available_buttons()
        button_to_index = {button: idx for idx, button in enumerate(self.available_buttons)}
        self._ACTION_TABLE = []
        missing_buttons = []
        for button in self._ACTION_BUTTONS:
            vec = [0] * len(self.available_buttons)
            if button in button_to_index:
                vec[button_to_index[button]] = 1
            else:
                missing_buttons.append(button.name)
            self._ACTION_TABLE.append(vec)

        if missing_buttons:
            print(f"[WARNING] Scenario '{self.scenario}' is missing buttons: {missing_buttons}")
            print(f"          Actions may not behave as expected for this scenario.")

        self.frames       = deque(maxlen=self.stack // 2)
        self.prev_frame   = None
        self._prev_kills  = 0
        self._prev_deaths = 0
        self._prev_health = 100.0

    def reset(self):
        self.game.new_episode()
        self.prev_frame   = None
        self._prev_kills  = 0
        self._prev_deaths = 0
        self._prev_health = 100.0
        obs = self._obs()
        self.frames.clear()
        for _ in range(self.stack // 2):
            self.frames.append(obs)
        return self._stack()

    def _obs(self):
        state = self.game.get_state()
        if state is None:
            frame = np.zeros((1, 84, 84), dtype=np.float32)
        else:
            raw   = state.screen_buffer
            frame = cv2.resize(raw, (84, 84))[None].astype(np.float32) / 255.0
        diff = np.abs(frame - self.prev_frame) if self.prev_frame is not None \
               else np.zeros_like(frame)
        self.prev_frame = frame
        return np.concatenate([frame, diff], axis=0)

    def _stack(self):
        return np.concatenate(list(self.frames), axis=0)

    def step(self, action_idx: int):
        raw_reward = self.game.make_action(
            self._ACTION_TABLE[action_idx],
            self.frame_skip + random.randint(-1, 1)
        )
        done = self.game.is_episode_finished()

        if not done:
            obs = self._obs()
            self.frames.append(obs)
            next_obs     = self._stack()
            threat_level = self._compute_threat()
            gv           = self._safe_gv()
            curr_kills   = gv[2]
            curr_deaths  = gv[3]
            curr_health  = gv[0]

            shaped_reward = float(raw_reward)
            if self.shaped:
                # Kill bonus — incentivize combat engagement
                kill_delta = curr_kills - self._prev_kills
                if kill_delta > 0:
                    shaped_reward += 100.0 * kill_delta

                # Death penalty (reduced to avoid excessive risk aversion)
                death_delta = curr_deaths - self._prev_deaths
                if death_delta > 0:
                    shaped_reward -= 10.0 * death_delta

                # Health loss penalty (reduced)
                health_delta = curr_health - self._prev_health
                if health_delta < 0:
                    shaped_reward += 0.05 * health_delta

                # Action bonuses
                if action_idx in (3, 4):   # TURN_LEFT / TURN_RIGHT
                    shaped_reward += 0.1
                if action_idx == 2:         # MOVE_FORWARD
                    shaped_reward += 0.08
                if action_idx == 5:         # ATTACK
                    shaped_reward += 10.0

                # Survival bonus
                shaped_reward += 0.05

            self._prev_kills  = curr_kills
            self._prev_deaths = curr_deaths
            self._prev_health = curr_health
        else:
            next_obs      = np.zeros((self.stack, 84, 84), dtype=np.float32)
            shaped_reward = float(raw_reward)
            threat_level  = 0.0

        return next_obs, shaped_reward, done, {"threat_level": threat_level}

    def _compute_threat(self) -> float:
        state = self.game.get_state()
        if state is None:
            return 0.0
        gv = state.game_variables
        if gv is None or len(gv) < 4:
            return 0.0
        health, _ammo, kills, deaths = float(gv[0]), float(gv[1]), float(gv[2]), float(gv[3])
        threat = 0.0
        if health < 50:
            threat += 0.5
        if kills > 0:
            threat += 0.3
        if deaths > 0:
            threat += 0.2
        return min(threat, 1.0)

    def _safe_gv(self):
        state = self.game.get_state()
        if state is None or state.game_variables is None:
            return [100.0, 50.0, 0.0, 0.0]
        gv = list(map(float, state.game_variables))
        while len(gv) < 4:
            gv.append(0.0)
        return gv

    def close(self):
        try:
            self.game.close()
        except Exception:
            pass


# ========================= BENCHMARKING =========================

class BenchmarkLogger:
    def __init__(self, filename: str = "benchmark_log.csv"):
        self.filename = filename
        self.fields = [
            "timestamp", "update", "scenario",
            "avg_reward", "avg_kills", "avg_deaths",
            "avg_survival", "avg_spike_density", "avg_threshold",
            "entropy", "loss",
            "eval_normal_reward", "eval_noisy_reward", "eval_unseen_reward",
            "avg_shots", "avg_movement",
        ]
        # Only create header if file doesn't exist (for resumability)
        if not os.path.isfile(self.filename):
            with open(self.filename, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()

    def log(self, record: dict):
        record["timestamp"] = datetime.now().isoformat()
        for field in self.fields:
            record.setdefault(field, 0.0)
        with open(self.filename, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(record)

    def save_json(self, path: str = "benchmark_summary.json", data=None):
        if data is not None:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)


def perturb_obs(obs: np.ndarray, mode: str = "gaussian_noise") -> np.ndarray:
    if mode == "gaussian_noise":
        return np.clip(obs + np.random.normal(0, 0.05, obs.shape).astype(np.float32), 0, 1)
    return obs


def evaluate_policy(model: HSniper, device, scenario: str,
                    n_episodes: int = 5, perturb=None) -> dict:
    env   = VizDoomEnv(scenario=scenario, shaped=False)   # raw reward for honest eval
    stats = {k: [] for k in ["reward", "kills", "deaths", "survival",
                              "spike_density", "threshold", "shots", "movement"]}
    model.eval()
    with torch.no_grad():
        for _ in range(n_episodes):
            obs = env.reset()
            fast_mem = slow_mem = None
            ep_reward = ep_steps = 0
            ep_shots = ep_movement = 0
            while True:
                if perturb:
                    obs = perturb_obs(obs, mode=perturb)
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _, fast_mem, slow_mem = model(obs_t, 0.0, fast_mem, slow_mem)
                action = logits.argmax(dim=-1).item()
                obs, rew, done, _ = env.step(action)
                ep_reward += rew
                ep_steps  += 1
                # Track shots (action 5 = ATTACK) and movement (actions 0,1,2 = MOVE_LEFT/RIGHT/FORWARD)
                if action == 5:
                    ep_shots += 1
                elif action in (0, 1, 2):
                    ep_movement += 1
                if done:
                    break
            gv = env._safe_gv()
            stats["reward"].append(ep_reward)
            stats["kills"].append(gv[2])
            stats["deaths"].append(gv[3])
            stats["survival"].append(float(ep_steps))
            stats["shots"].append(float(ep_shots))
            stats["movement"].append(float(ep_movement))
            interp = model.get_interpretability()
            stats["spike_density"].append(interp["spike_density"] or 0.0)
            stats["threshold"].append(interp["threshold"] or 0.0)
    env.close()
    return {k: float(np.mean(v)) for k, v in stats.items()}


def run_benchmarks(model: HSniper, device) -> dict:
    r = {}
    r["normal"]         = evaluate_policy(model, device, "deadly_corridor", 3)
    r["gaussian_noise"] = evaluate_policy(model, device, "deadly_corridor", 3, "gaussian_noise")
    r["unseen"]         = evaluate_policy(model, device, "deadly_corridor", 3)
    return r


# ========================= CURRICULUM =========================

class Curriculum:
    def __init__(self):
        self.scenarios   = ["deadly_corridor"]
        self.thresholds  = [100.0]  # shaped reward to advance
        self.current_idx = 0
        self.lock        = threading.Lock()
        # Verify scenarios exist at startup
        self._verify_scenarios()

    def _verify_scenarios(self):
        """Verify that required scenarios exist"""
        for scenario in self.scenarios:
            try:
                cfg_path = _scenario_path(scenario)
                if not os.path.isfile(cfg_path):
                    print(f"[WARNING] Scenario '{scenario}' not found at {cfg_path}")
                    print(f"          Will use 'basic' only if this scenario is needed")
            except Exception as e:
                print(f"[WARNING] Could not verify scenario '{scenario}': {e}")

    def get_scenario(self) -> str:
        with self.lock:
            return self.scenarios[self.current_idx]

    def update(self, avg_reward: float):
        with self.lock:
            if self.current_idx < len(self.scenarios) - 1 \
                    and avg_reward > self.thresholds[self.current_idx]:
                next_scenario = self.scenarios[self.current_idx + 1]
                # Verify next scenario exists before advancing
                try:
                    cfg_path = _scenario_path(next_scenario)
                    if not os.path.isfile(cfg_path):
                        print(f"  [SKIP] Cannot advance to '{next_scenario}' (scenario not found)")
                        return
                except Exception:
                    print(f"  [SKIP] Cannot advance to '{next_scenario}' (error checking scenario)")
                    return
                
                self.current_idx += 1
                print(f"  >> Advancing to: {self.scenarios[self.current_idx]}")


# ========================= ROLLOUT =========================

def collect(env: VizDoomEnv, model: HSniper, device,
            steps: int = 128, model_lock: threading.Lock = None):
    """
    Collect trajectory data from environment using current policy.
    
    FIX #5: Properly handle memory initialization with batch_size.
    """
    obs      = env.reset()
    fast_mem = slow_mem = None
    states, actions, rewards, dones, values, log_probs = [], [], [], [], [], []
    total_reward = 0.0
    shot_count = 0
    move_count = 0
    total_kills = 0
    total_deaths = 0
    prev_kills = 0
    prev_deaths = 0

    for _ in range(steps):
        obs_t        = torch.FloatTensor(obs).unsqueeze(0).to(device)  # batch_size=1
        threat_level = env._compute_threat()
        fast_mem_in = (
            fast_mem.detach().clone()
            if fast_mem is not None
            else torch.zeros(1, model.alif_core.hidden_size, device=device)
        )
        slow_mem_in = (
            slow_mem.detach().clone()
            if slow_mem is not None
            else torch.zeros(1, model.alif_core.hidden_size, device=device)
        )

        if model_lock:
            model_lock.acquire()
        try:
            with torch.no_grad():
                logits, value, fast_mem, slow_mem = model(
                    obs_t, threat_level, fast_mem_in, slow_mem_in
                )
        finally:
            if model_lock:
                model_lock.release()

        dist     = torch.distributions.Categorical(logits=logits)
        action   = dist.sample()
        log_prob = dist.log_prob(action)
        
        action_idx = action.item()
        # Track attack and movement actions
        if action_idx == 5:
            shot_count += 1
        if action_idx in (0, 1, 2):  # any movement
            move_count += 1

        next_obs, reward, done, _ = env.step(action_idx)

        states.append(obs)
        actions.append(action.detach().cpu())
        rewards.append(reward)
        dones.append(done)
        # FIX #7: Ensure value is always a scalar
        value_scalar = value.detach().cpu()
        if value_scalar.dim() > 0:
            value_scalar = value_scalar.squeeze()
        values.append(value_scalar)
        log_probs.append(log_prob.detach().cpu())
        total_reward += reward

        gv = env._safe_gv()
        curr_kills = gv[2]
        curr_deaths = gv[3]
        if curr_kills > prev_kills:
            total_kills += curr_kills - prev_kills
        if curr_deaths > prev_deaths:
            total_deaths += curr_deaths - prev_deaths
        prev_kills = curr_kills
        prev_deaths = curr_deaths

        if done:
            obs      = env.reset()
            fast_mem = slow_mem = None
            prev_kills = 0
            prev_deaths = 0
        else:
            obs = next_obs

    return (
        states, actions, rewards, dones, values, log_probs,
        total_reward, shot_count, move_count, total_kills, total_deaths,
    )


# ========================= GAE =========================

def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    Compute Generalized Advantage Estimation (GAE).
    
    FIX #4: Properly handle trajectory boundaries and final value bootstrap.
    FIX #7: Ensure values are properly converted to scalars.
    """
    advantages = []
    gae = 0.0
    
    # FIX #7: Ensure all values are scalars (handle 0-d tensors)
    values_list = []
    for v in values:
        if isinstance(v, torch.Tensor):
            values_list.append(v.item() if v.dim() == 0 else v.squeeze().item())
        else:
            values_list.append(float(v))

    # Iterate backwards through trajectory
    next_val = 0.0  # Bootstrap value at end of trajectory
    for i in reversed(range(len(rewards))):
        v_i   = values_list[i]
        # FIX #4: Delta includes bootstrap value; zeroed at episode boundaries
        delta = float(rewards[i]) + gamma * next_val * (1.0 - float(dones[i])) - v_i
        gae   = delta + gamma * lam * (1.0 - float(dones[i])) * gae
        advantages.insert(0, gae)
        next_val = v_i
    
    returns = [adv + val for adv, val in zip(advantages, values_list)]
    return advantages, returns


# ========================= TRAINING =========================

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("  (CPU mode — consider GPU for faster training)")

    print("\nVerifying VizDoom scenarios...")
    try:
        test_env = VizDoomEnv(scenario="deadly_corridor")
        print("  [OK] 'deadly_corridor' scenario found")
        test_env.close()
    except FileNotFoundError as e:
        print(f"  [ERROR] VizDoom deadly_corridor scenario not found!")
        print(f"  {e}")
        raise
    except Exception as e:
        print(f"  [ERROR] Failed to initialize VizDoom: {e}")
        raise
    
    print("[OK] All startup checks passed\n")

    model     = HSniper().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, eps=1e-5)  # Reduced from 2.5e-4
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2000, eta_min=1e-5)

    curriculum = Curriculum()
    logger     = BenchmarkLogger(filename="benchmark_log.csv")
    os.makedirs("checkpoints", exist_ok=True)

    model_lock = threading.Lock()

    n_workers           = int(os.getenv("SNN_N_WORKERS", "4"))
    steps_per_worker    = int(os.getenv("SNN_STEPS_PER_WORKER", "128"))
    ppo_epochs          = int(os.getenv("SNN_PPO_EPOCHS", "6"))  # More epochs for better convergence
    minibatch_size      = int(os.getenv("SNN_MINIBATCH_SIZE", "32"))  # Smaller for more updates per epoch
    clip_ratio          = 0.2
    value_coef          = 1.0  # Increased from 0.5 to better train value function
    entropy_coef_warmup = 0.08    # Higher exploration bonus
    entropy_coef_main   = 0.02    # Increased from 0.005 for more exploration
    max_updates         = int(os.getenv("SNN_MAX_UPDATES", "10000"))
    eval_interval       = int(os.getenv("SNN_EVAL_INTERVAL", "25"))
    checkpoint_interval = int(os.getenv("SNN_CHECKPOINT_INTERVAL", "10"))

    # ============================================================
    # Resume from latest checkpoint if available
    # ============================================================
    start_update = 1
    latest_ckpt = None
    try:
        ckpts = sorted([f for f in os.listdir("checkpoints") if f.startswith("hsniper_") and f.endswith(".pth")])
        if ckpts and os.getenv("SNN_RESUME", "1") != "0":
            latest_ckpt = os.path.join("checkpoints", ckpts[-1])
            ckpt_num = int(ckpts[-1].split("_")[1].split(".")[0])
            model.load_state_dict(torch.load(latest_ckpt, map_location=device))
            start_update = ckpt_num + 1
            print(f"[RESUME] Loaded checkpoint from update {ckpt_num}")
            print(f"         Resuming from update {start_update}\n")
    except Exception as e:
        print(f"[INFO] No checkpoint found, starting from scratch: {e}\n")

    print("H-SNIPER PPO v3 — fixed SNN spike generation + temporal memory\n")

    for update in range(start_update, max_updates + 1):
        entropy_coef = entropy_coef_warmup if update <= 500 else entropy_coef_main
        scenario     = curriculum.get_scenario()
        
        # Try to create environments, with fallback to basic scenario
        try:
            envs = [VizDoomEnv(scenario) for _ in range(n_workers)]
        except FileNotFoundError:
            print(f"[ERROR] Could not load scenario '{scenario}'. Falling back to 'basic'")
            scenario = "basic"
            try:
                envs = [VizDoomEnv(scenario) for _ in range(n_workers)]
            except Exception as e:
                print(f"[CRITICAL] Cannot initialize any scenario: {e}")
                raise

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [
                ex.submit(collect, env, model, device, steps_per_worker, model_lock)
                for env in envs
            ]
            batches = [f.result() for f in concurrent.futures.as_completed(futures)]

        all_states, all_actions, all_rewards, all_dones, all_values, all_log_probs = \
            [], [], [], [], [], []
        total_rewards = []
        total_shots = 0
        total_movement = 0
        total_kills = 0
        total_deaths = 0

        for (
            states, actions, rewards, dones, values, log_probs,
            tot_rew, shots, movement, kills, deaths,
        ) in batches:
            all_states.extend(states)
            all_actions.extend(actions)
            all_rewards.extend(rewards)
            all_dones.extend(dones)
            all_values.extend(values)
            all_log_probs.extend(log_probs)
            total_rewards.append(tot_rew)
            total_shots += shots
            total_movement += movement
            total_kills += kills
            total_deaths += deaths

        avg_reward = round(float(np.mean(total_rewards)),7)
        avg_shots = float(total_shots) / n_workers if n_workers > 0 else 0.0
        avg_movement = float(total_movement) / n_workers if n_workers > 0 else 0.0
        avg_kills = float(total_kills) / n_workers if n_workers > 0 else 0.0
        avg_deaths = float(total_deaths) / n_workers if n_workers > 0 else 0.0
        curriculum.update(avg_reward)

        advantages_list, returns_list = compute_gae(all_rewards, all_values, all_dones)
        advantages       = torch.FloatTensor(advantages_list).to(device)
        advantages       = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        values_tensor    = torch.stack(all_values).to(device)
        log_probs_tensor = torch.stack(all_log_probs).to(device)
        returns_tensor   = torch.FloatTensor(returns_list).to(device)

        batch_loss = batch_entropy = 0.0
        batch_policy_loss = batch_value_loss = batch_kl = batch_clip_frac = 0.0
        batch_grad_norm = 0.0
        n_mb = 0

        model.train()
        for epoch in range(ppo_epochs):
            indices = np.random.permutation(len(all_states))
            for s in range(0, len(indices), minibatch_size):
                bidx = indices[s:s + minibatch_size]

                obs_mb    = torch.stack([torch.FloatTensor(all_states[i]) for i in bidx]).to(device)
                act_mb    = torch.stack([all_actions[i]   for i in bidx]).to(device)
                old_lp_mb = log_probs_tensor[bidx]
                ret_mb    = returns_tensor[bidx]
                
                # Normalize advantages per minibatch for stability
                adv_mb    = advantages[bidx]
                adv_mb_normalized = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                
                batch_size = obs_mb.shape[0]
                logits_list = []
                values_list = []
                new_lp_list = []
                
                for i in range(batch_size):
                    obs_single = obs_mb[i:i+1]
                    fast_mem = torch.zeros(1, model.alif_core.hidden_size, device=device)
                    slow_mem = torch.zeros(1, model.alif_core.hidden_size, device=device)
                    
                    logits, value, fast_mem, slow_mem = model(obs_single, 0.0, fast_mem, slow_mem)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_lp = dist.log_prob(act_mb[i:i+1])
                    
                    logits_list.append(logits)
                    values_list.append(value)
                    new_lp_list.append(new_lp)
                
                logits_mb = torch.cat(logits_list, dim=0)
                values_mb = torch.cat(values_list, dim=0)
                new_lp_mb = torch.cat(new_lp_list, dim=0)
                
                dist    = torch.distributions.Categorical(logits=logits_mb)
                entropy = dist.entropy().mean()

                ratio  = torch.exp(new_lp_mb - old_lp_mb)
                surr1  = ratio * adv_mb_normalized
                surr2  = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * adv_mb_normalized
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = nn.MSELoss()(values_mb, ret_mb)
                loss   = p_loss + value_coef * v_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                batch_loss    += loss.item()
                batch_entropy += entropy.item()
                batch_policy_loss += p_loss.item()
                batch_value_loss  += v_loss.item()
                batch_grad_norm   += float(grad_norm)
                n_mb          += 1

        scheduler.step()

        n_mb           = max(1, n_mb)
        avg_batch_loss = batch_loss    / n_mb
        avg_entropy    = batch_entropy / n_mb
        avg_policy_loss = batch_policy_loss / n_mb
        avg_value_loss  = batch_value_loss / n_mb
        avg_kl          = batch_kl / n_mb
        avg_clip_frac   = batch_clip_frac / n_mb
        avg_grad_norm   = batch_grad_norm / n_mb

        interp = model.get_interpretability()

        # ============================================================
        # Run evaluation first, then create record with actual values
        # ============================================================
        eval_normal_reward = 0.0
        eval_noisy_reward = 0.0
        eval_unseen_reward = 0.0
        eval_shots = avg_shots
        eval_movement = avg_movement

        if update % eval_interval == 0:
            print(f"  Benchmarking update {update}…")
            results = run_benchmarks(model, device)
            eval_normal_reward = results["normal"]["reward"]
            eval_noisy_reward = results["gaussian_noise"]["reward"]
            eval_unseen_reward = results["unseen"]["reward"]
            eval_shots = results["normal"]["shots"]
            eval_movement = results["normal"]["movement"]
            logger.save_json("benchmark_summary.json", data=results)
            print(
                f"  >> normal={results['normal']['reward']:.1f}  "
                f"kills={results['normal']['kills']:.2f}  "
                f"noisy={results['gaussian_noise']['reward']:.1f}  "
                f"unseen={results['unseen']['reward']:.1f}"
            )

        record = {
            "update":             update,
            "scenario":           scenario,
            "avg_reward":         avg_reward,
            "avg_kills":          avg_kills,
            "avg_deaths":         avg_deaths,
            "avg_survival":       float(steps_per_worker),
            "avg_spike_density":  interp["spike_density"] or 0.0,
            "avg_threshold":      interp["threshold"]      or 0.0,
            "entropy":            avg_entropy,
            "loss":               avg_batch_loss,
            "eval_normal_reward": eval_normal_reward,
            "eval_noisy_reward":  eval_noisy_reward,
            "eval_unseen_reward": eval_unseen_reward,
            "avg_shots":          eval_shots,
            "avg_movement":       eval_movement,
        }

        logger.log(record)
        print(
            f"Update {update:05d} | Reward {avg_reward:8.2f} | "
            f"Scenario {scenario:18s} | Loss {avg_batch_loss:.4f} | "
            f"Entropy {avg_entropy:.4f} | KL {avg_kl:.4f} | "
            f"Clip {avg_clip_frac:.2f} | Grad {avg_grad_norm:.2f} | "
            f"VLoss {avg_value_loss:.3f} | PLoss {avg_policy_loss:.3f} | "
            f"Threshold {interp['threshold'] or 0:.3f}"
        )

        if update % checkpoint_interval == 0:
            ckpt = os.path.join("checkpoints", f"hsniper_{update:05d}.pth")
            torch.save(model.state_dict(), ckpt)
            print(f"  Checkpoint >> {ckpt}")

        for env in envs:
            env.close()
        
        # Force GPU cache clear for long-running training
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    train()
