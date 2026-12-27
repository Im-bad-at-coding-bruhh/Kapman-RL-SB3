import numpy as np
import zmq
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register

GRID_HEIGHT = 31
GRID_WIDTH = 28
NUM_CHANNELS = 9   # 0 walls | 1 kapman | 2 hunters | 3 prey | 4 pills | 5 energizers
                   # 6 lives | 7 hunter BFS threat | 8 pellet distance field

GAMMA = 0.995              
STEP_PENALTY = -0.03

COMPLETION_BONUS = 100.0
MAX_EPISODE_STEPS = 2000

# Potential-based shaping: phi(s) = -PBRS_SCALE * (BFS distance from Kapman to nearest pellet).
# Reward added each step is  gamma * phi(s') - phi(s)  (phi(terminal) = 0), which is
# policy-invariant: it speeds up credit assignment without changing the optimal policy.
USE_PBRS = True
PBRS_SCALE = 0.03
PELLET_FIELD_D = 64.0       # MUST match PELLET_FIELD_D in the C++ getObservationString()

register(
    id="Kapman-v3",
    entry_point="kapman:KapmanEnv",
)


class KapmanEnv(gym.Env):
    def __init__(self, port=5555):

        super().__init__()

        self.port = port
        self.max_steps = MAX_EPISODE_STEPS

        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(NUM_CHANNELS, GRID_HEIGHT, GRID_WIDTH),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(4)

        self.action_map = {
            0: "0",  # UP
            1: "1",  # DOWN
            2: "2",  # LEFT
            3: "3",  # RIGHT
        }

        self.zmq_endpoint = f"ipc:///tmp/kapman_{port}.ipc"

        self.context = zmq.Context()
        self.socket = self._make_socket()

        print(f"[KapmanEnv v3] Connecting to Kapman ZMQ server at {self.zmq_endpoint}...")
        self.socket.connect(self.zmq_endpoint)

        self.init_pellets = 240
        self.init_energyizers = 4
        self.last_pellets = 240
        self.last_energyizer = 4
        self.last_ghost = 0.0
        self.last_potential = 0.0
        self.completed = 0
        self.steps = 0

        self.last_obs = np.zeros(
            (NUM_CHANNELS, GRID_HEIGHT, GRID_WIDTH),
            dtype=np.float32
        )

    def _make_socket(self):
        sock = self.context.socket(zmq.REQ)
        sock.setsockopt(zmq.RCVTIMEO, 5000)
        sock.setsockopt(zmq.SNDTIMEO, 5000)
        sock.setsockopt(zmq.REQ_RELAXED, 1)
        sock.setsockopt(zmq.REQ_CORRELATE, 1)
        sock.setsockopt(zmq.LINGER, 0)
        return sock

    def _parse_observation(self, raw_bytes: bytes):
        header = np.frombuffer(raw_bytes[:24], dtype=np.float32)

        is_dead = float(header[0])
        termin = bool(int(header[1]))
        ghosts = float(header[2])
        pellets = int(header[3])
        energyizers = int(header[4])
        lives = int(header[5])

        state_np = np.frombuffer(raw_bytes[24:], dtype=np.float32).reshape(
            NUM_CHANNELS, GRID_HEIGHT, GRID_WIDTH
        ).copy()

        return is_dead, ghosts, state_np, pellets, energyizers, termin, lives

    def _potential(self, obs):
        """phi(s) = -PBRS_SCALE * distance to nearest pellet, read from the C++ distance field."""
        pos = np.argwhere(obs[1] > 0.5)
        if len(pos) == 0:
            return self.last_potential  # no position info: no shaping this step
        r, c = pos[0]
        dist = (1.0 - float(obs[8, r, c])) * PELLET_FIELD_D   # field is clamped at 0 -> dist <= D
        return -PBRS_SCALE * dist

    def _send_command(self, cmd_str, max_retries=3):
        for attempt in range(max_retries):
            try:
                self.socket.send_string(cmd_str)
                return self.socket.recv()
            except (zmq.Again, zmq.ZMQError) as e:
                self._reconnect()
        raise RuntimeError(f"ZMQ failed after {max_retries} retries for command: {cmd_str}")

    def action_masks(self):
        """Strict physical wall masking. Prevents running into walls or out-of-bounds."""
        obs = self.last_obs
        kapman = obs[1]
        positions = np.argwhere(kapman > 0.5)

        if len(positions) == 0:
            return np.ones(self.action_space.n, dtype=bool)

        row, col = positions[0]
        walls = obs[0]

        mask = np.ones(4, dtype=bool)

        if row == 0 or walls[row - 1, col] > 0.5:
            mask[0] = False
        if row == GRID_HEIGHT - 1 or walls[row + 1, col] > 0.5:
            mask[1] = False
        if walls[row, (col - 1) % GRID_WIDTH] > 0.5:
            mask[2] = False
        if walls[row, (col + 1) % GRID_WIDTH] > 0.5:
            mask[3] = False

        if not np.any(mask):
            mask[:] = True

        return mask

    def _reconnect(self):
        try:
            self.socket.close(linger=0)
        except Exception:
            pass
        self.socket = self._make_socket()
        self.socket.connect(self.zmq_endpoint)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.last_ghost = 0.0
        cmd = "RESET"
        self.max_steps = MAX_EPISODE_STEPS

        raw_vals = self._send_command(cmd)
        _, _, self.last_obs, pellets, energyizers, _, _ = self._parse_observation(raw_vals)

        self.init_pellets = pellets
        self.init_energyizers = energyizers
        self.last_pellets = pellets
        self.last_energyizer = energyizers

        self.last_potential = 0.0
        self.last_potential = self._potential(self.last_obs) if USE_PBRS else 0.0

        return self.last_obs, {}

    def step(self, action):
        self.steps += 1

        action_idx = int(action) if np.isscalar(action) else int(action[0])
        raw_vals = self._send_command(self.action_map[action_idx])
        is_dead, ghosts, obs, pellets, energyizers, termin, lives = self._parse_observation(raw_vals)

        reward = STEP_PENALTY

        pellet_gain = self.last_pellets - pellets
        if pellet_gain > 0:
            reward += pellet_gain

        energyizer_gain = self.last_energyizer - energyizers
        if energyizer_gain > 0:
            reward += energyizer_gain

        ghost_gain = ghosts - self.last_ghost
        if ghost_gain > 0:
            reward += ghost_gain

        # Death penalty from C++: -10 per life lost, -25 on final death
        reward += is_dead

        success = False
        if pellets == 0 and energyizers == 0:
            termin = True
            success = True
            reward += COMPLETION_BONUS
            self.completed += 1

        truncated = (not termin) and self.steps >= self.max_steps

        # Potential-based shaping (phi(terminal) = 0)
        if USE_PBRS:
            phi_next = 0.0 if termin else self._potential(obs)
            reward += GAMMA * phi_next - self.last_potential
            self.last_potential = phi_next

        self.last_pellets = pellets
        self.last_energyizer = energyizers
        self.last_ghost = ghosts
        self.last_obs = obs

        info = {
            "pellets_remaining": pellets,
            "pellets_eaten": self.init_pellets - pellets,
            "energyizers_remaining": energyizers,
            "lives": lives,
            "Completed": self.completed
        }
        if termin or truncated:
            info["is_success"] = success

        return self.last_obs, reward, termin, truncated, info

    def close(self):
        if hasattr(self, 'socket') and self.socket:
            self.socket.close(linger=0)

        if hasattr(self, 'context') and self.context:
            self.context.term()