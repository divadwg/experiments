import random
import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class Agent:
    group: str
    religiosity: float          # r_i: religious identity salience
    civic_identity: float       # c_i: shared civic identity salience
    economic_identity: float    # shared economic/project identity salience
    boundary: float             # b_i: agent-level boundary strength (evolves)
    tolerance: float            # tau_i: threshold before defensive reaction


class ReligionIdentityABM:
    """
    Agent-based model implementing the Religion Growth + Threat Dynamics framework.

    Two layers:
      Layer 1 - Population formation: groups grow via expansion (E_i = p*u*I)
                and persist via retention (P_i = v+b+k+d). Conversion and
                secularisation shift agents between groups.
      Layer 2 - Threat / interaction: perceived threat phi_i drives a sigmoid
                phase-change T_i. Above threshold, identity hardens, boundaries
                rise, mixing falls. Below threshold, de-escalation forces
                soften identity, rebuild civic ties, and increase tolerance.

    De-escalation mechanisms:
      - Contact-based tolerance: peaceful mixed-group exposure raises tau_i
      - Civic identity recovery: shared civic boost rebuilds after shock ends
      - Religiosity mean-reversion: without sustained threat, r_i decays
      - Boundary softening: low-threat mixing erodes boundary strength
      - Diversity-seeking swaps: high-civic agents resist segregation
    """

    def __init__(
        self,
        n_agents: int = 800,
        neighbourhood_size: int = 20,
        seed: int = 42,
        shock_start: int = 40,
        shock_end: int = 55,
    ):
        self.rng = random.Random(seed)
        self.n_agents = n_agents
        self.neighbourhood_size = neighbourhood_size
        self.shock_start = shock_start
        self.shock_end = shock_end

        # Group structural parameters (toy values).
        # p = proselytising, u = universality/portability, I = institutional strength
        # v = vertical transmission, b = boundary strength (group baseline)
        # k = kin embedding, d = diaspora portability
        # l = legal/public scope, m = migration rate
        self.group_params: Dict[str, Dict[str, float]] = {
            "Christian": {"p": 0.45, "u": 0.70, "I": 0.65, "v": 0.55, "b": 0.35, "k": 0.25, "d": 0.40, "l": 0.30, "m": 0.005},
            "Muslim":    {"p": 0.30, "u": 0.60, "I": 0.70, "v": 0.75, "b": 0.70, "k": 0.70, "d": 0.50, "l": 0.80, "m": 0.008},
            "Jewish":    {"p": 0.05, "u": 0.25, "I": 0.60, "v": 0.85, "b": 0.85, "k": 0.85, "d": 0.80, "l": 0.55, "m": 0.002},
            "Secular":   {"p": 0.20, "u": 0.80, "I": 0.30, "v": 0.40, "b": 0.20, "k": 0.15, "d": 0.60, "l": 0.10, "m": 0.003},
        }

        # Derived: expansion capacity E_i and persistence capacity P_i
        self.expansion: Dict[str, float] = {}
        self.persistence: Dict[str, float] = {}
        for g, p in self.group_params.items():
            self.expansion[g] = p["p"] * p["u"] * p["I"]       # E_i = p * u * I
            self.persistence[g] = p["v"] + p["b"] + p["k"] + p["d"]  # P_i = v + b + k + d

        # Population dynamics scaling.
        self.alpha = 0.003      # expansion scaling
        self.beta = 0.001       # persistence scaling
        self.gamma = 0.004      # baseline loss rate

        # Cultural distance matrix.
        self.distance: Dict[Tuple[str, str], float] = {}
        groups = list(self.group_params.keys())
        default = {
            ("Christian", "Muslim"): 0.55,
            ("Christian", "Jewish"): 0.30,
            ("Christian", "Secular"): 0.25,
            ("Muslim", "Jewish"): 0.50,
            ("Muslim", "Secular"): 0.60,
            ("Jewish", "Secular"): 0.45,
        }
        for g1 in groups:
            for g2 in groups:
                if g1 == g2:
                    self.distance[(g1, g2)] = 0.0
                else:
                    key = tuple(sorted((g1, g2)))
                    self.distance[(g1, g2)] = default.get(key, 0.5)

        # Environment variables.
        self.economic_stress = 0.12         # e
        self.shock = 0.0                    # x
        self.elite_amplification = 0.0      # u (media/elite amplification)
        self.state_openness = 0.60          # h (state openness to pluralism)
        self.shared_civic_boost = 0.58
        self.shared_economic_boost = 0.45

        # Identity update coefficients.
        self.a1 = 0.08          # religiosity gain from threat
        self.a2 = 0.04          # religiosity dampening from shared identity (de-escalation)
        self.g1 = 0.04          # civic gain from mixing (de-escalation)
        self.g2 = 0.05          # civic loss from threat
        self.b1 = 0.06          # boundary hardening from threat
        self.b2 = 0.03          # boundary softening from mixing (de-escalation)

        # De-escalation parameters.
        self.tolerance_learning_rate = 0.008    # how fast tolerance grows from peaceful contact
        self.religiosity_decay = 0.02           # mean-reversion rate when threat is low
        self.civic_recovery_rate = 0.02         # how fast civic boost rebuilds post-shock

        # Political activation.
        self.delta = 0.03       # activation boost from low state openness

        self.agents: List[Agent] = []
        self._init_agents()

    def _init_agents(self) -> None:
        shares = {
            "Christian": 0.42,
            "Muslim": 0.16,
            "Jewish": 0.03,
            "Secular": 0.39,
        }
        counts = {g: int(self.n_agents * s) for g, s in shares.items()}
        counts["Secular"] += self.n_agents - sum(counts.values())

        for group, count in counts.items():
            gp = self.group_params[group]
            for _ in range(count):
                if group == "Secular":
                    religiosity = self.rng.uniform(0.10, 0.28)
                    civic_identity = self.rng.uniform(0.45, 0.75)
                    economic_identity = self.rng.uniform(0.30, 0.55)
                else:
                    religiosity = self.rng.uniform(0.35, 0.70 if group == "Muslim" else 0.60)
                    civic_identity = self.rng.uniform(0.20, 0.55)
                    economic_identity = self.rng.uniform(0.15, 0.45)

                total = religiosity + civic_identity + economic_identity
                religiosity /= total
                civic_identity /= total
                economic_identity /= total

                boundary = gp["b"] + self.rng.uniform(-0.05, 0.05)
                boundary = max(0.05, min(0.95, boundary))

                tolerance = self.rng.uniform(0.35, 0.70) - 0.15 * gp["b"]
                tolerance = max(0.10, min(0.95, tolerance))

                self.agents.append(
                    Agent(
                        group=group,
                        religiosity=religiosity,
                        civic_identity=civic_identity,
                        economic_identity=economic_identity,
                        boundary=boundary,
                        tolerance=tolerance,
                    )
                )
        self.rng.shuffle(self.agents)

    def _shared_identity(self, a: Agent, b: Agent) -> float:
        """y_i: shared identity across group lines (civic + economic)."""
        civic = min(a.civic_identity, b.civic_identity) * self.shared_civic_boost
        econ = min(a.economic_identity, b.economic_identity) * self.shared_economic_boost
        return civic + econ

    def _local_neighbours(self, i: int) -> List[int]:
        half = self.neighbourhood_size // 2
        idxs = []
        for d in range(1, half + 1):
            idxs.append((i - d) % self.n_agents)
            idxs.append((i + d) % self.n_agents)
        return idxs

    def _mixing_rate(self, agent: Agent, neighbours: List["Agent"]) -> float:
        """m_ij proxy: fraction of neighbours from other groups."""
        if not neighbours:
            return 0.0
        outgroup = sum(1 for n in neighbours if n.group != agent.group)
        return outgroup / len(neighbours)

    def _update_environment(self, t: int) -> None:
        # Economic stress builds over time.
        self.economic_stress = 0.12 + 0.08 * min(1.0, t / 80)

        # Shock window.
        self.shock = 0.20 if self.shock_start <= t < self.shock_end else 0.0

        # Elite amplification rises during shock, fades after.
        if self.shock_start <= t < self.shock_end:
            self.elite_amplification = 0.08
        elif t >= self.shock_end:
            fade = min(1.0, (t - self.shock_end) / 30)
            self.elite_amplification = 0.08 * (1.0 - fade)
        else:
            self.elite_amplification = 0.0

        # DE-ESCALATION: shared identity weakens during shock but recovers after.
        if t < self.shock_start:
            self.shared_civic_boost = 0.58
            self.shared_economic_boost = 0.45
        elif t < self.shock_end:
            # Deteriorates during shock.
            self.shared_civic_boost = 0.46
            self.shared_economic_boost = 0.35
        else:
            # Gradual recovery toward pre-shock levels.
            recovery = min(1.0, (t - self.shock_end) / 60)
            self.shared_civic_boost = 0.46 + recovery * (0.58 - 0.46)
            self.shared_economic_boost = 0.35 + recovery * (0.45 - 0.35)

    def _compute_threat(self, agent: Agent, neighbours: List["Agent"]) -> float:
        """
        phi_i = sum_j(n_j * d_ij / (m_ij + eps)) + e + x + u - y_i

        Agent-level approximation: use local neighbourhood fractions as n_j,
        and local mixing rate as m_ij.
        """
        if not neighbours:
            return 0.0

        eps = 0.05
        mixing = self._mixing_rate(agent, neighbours)
        avg_shared = sum(self._shared_identity(agent, n) for n in neighbours) / len(neighbours)

        # Group fractions in neighbourhood.
        group_counts: Dict[str, int] = {}
        for n in neighbours:
            group_counts[n.group] = group_counts.get(n.group, 0) + 1

        phi = 0.0
        for g, count in group_counts.items():
            if g == agent.group:
                continue
            n_j = count / len(neighbours)
            d_ij = self.distance[(agent.group, g)]
            phi += n_j * d_ij / (mixing + eps)

        phi += self.economic_stress + self.shock + self.elite_amplification
        phi -= avg_shared
        return max(0.0, phi)

    def step(self, t: int) -> None:
        self._update_environment(t)
        next_agents: List[Agent] = []

        for i, agent in enumerate(self.agents):
            neighbours = [self.agents[j] for j in self._local_neighbours(i)]
            if not neighbours:
                next_agents.append(agent)
                continue

            params = self.group_params[agent.group]
            mixing = self._mixing_rate(agent, neighbours)
            avg_shared = sum(self._shared_identity(agent, n) for n in neighbours) / len(neighbours)

            # --- LAYER 2: Threat and phase change ---
            phi = self._compute_threat(agent, neighbours)
            T_i = 1.0 / (1.0 + math.exp(-8.0 * (phi - agent.tolerance)))

            # --- IDENTITY DYNAMICS (with symmetric de-escalation) ---

            # r_i(t+1) = r_i + a1*T_i - a2*y_i
            # De-escalation: mean-reversion when threat is low.
            religiosity = agent.religiosity
            religiosity += self.a1 * T_i
            religiosity -= self.a2 * avg_shared
            # Mean-reversion toward group baseline when calm.
            calm = 1.0 - T_i
            if agent.group == "Secular":
                r_baseline = 0.18
            else:
                r_baseline = 0.40
            religiosity -= self.religiosity_decay * calm * (agent.religiosity - r_baseline)

            # c_i(t+1) = c_i + g1*m - g2*T_i
            civic_identity = agent.civic_identity
            civic_identity += self.g1 * mixing       # mixing builds civic ties
            civic_identity -= self.g2 * T_i          # threat erodes them

            # economic identity: grows with low stress, shrinks with threat.
            economic_identity = agent.economic_identity
            economic_identity += 0.03 * (1.0 - self.economic_stress) * calm
            economic_identity -= 0.03 * T_i

            # b_i(t+1) = b_i + b1*T_i - b2*m
            boundary = agent.boundary
            boundary += self.b1 * T_i
            boundary -= self.b2 * mixing             # mixing softens boundaries
            boundary = max(0.05, min(0.95, boundary))

            # DE-ESCALATION: tolerance learning from peaceful contact.
            # If exposed to outgroup but threat is below threshold, tolerance grows.
            if mixing > 0.15 and phi < agent.tolerance:
                tolerance = agent.tolerance + self.tolerance_learning_rate * mixing * calm
            else:
                tolerance = agent.tolerance
            tolerance = max(0.10, min(0.95, tolerance))

            # --- LAYER 1: Population dynamics (conversion / secularisation) ---

            # Expansion-driven conversion: secular agents may join proselytising groups.
            if agent.group == "Secular":
                group_counts: Dict[str, int] = {}
                for n in neighbours:
                    if n.group != "Secular":
                        group_counts[n.group] = group_counts.get(n.group, 0) + 1

                if group_counts:
                    dominant = max(group_counts, key=group_counts.get)
                    n_j = group_counts[dominant] / len(neighbours)
                    E_dom = self.expansion[dominant]
                    # alpha * E_i * (1 - n_i): conversion proportional to expansion capacity
                    convert_prob = self.alpha * E_dom * n_j * (1.0 - agent.religiosity)
                    if n_j > 0.40 and self.rng.random() < convert_prob:
                        agent = Agent(
                            group=dominant,
                            religiosity=max(0.35, religiosity),
                            civic_identity=max(0.10, civic_identity),
                            economic_identity=max(0.10, economic_identity),
                            boundary=self.group_params[dominant]["b"],
                            tolerance=tolerance,
                        )
                        params = self.group_params[agent.group]
                        boundary = agent.boundary

            # Persistence-driven retention vs secularisation drift.
            # gamma * n_i loss, offset by beta * P_i retention.
            if agent.group != "Secular":
                P_i = self.persistence[agent.group]
                retention = self.beta * P_i
                loss = self.gamma
                # Net secularisation probability: loss - retention, modulated by
                # shared identity (high shared identity = easier to secularise)
                # and boundary (high boundary = harder to leave).
                net_loss = max(0.0, loss - retention) + 0.010 * avg_shared * (1.0 - boundary)
                if self.rng.random() < net_loss:
                    agent = Agent(
                        group="Secular",
                        religiosity=min(0.28, religiosity),
                        civic_identity=max(0.35, civic_identity + 0.12),
                        economic_identity=max(0.20, economic_identity + 0.05),
                        boundary=0.20,
                        tolerance=tolerance + 0.05,
                    )
                    boundary = agent.boundary

            # Normalise identity saliences.
            total = religiosity + civic_identity + economic_identity
            if total > 0:
                religiosity /= total
                civic_identity /= total
                economic_identity /= total

            next_agents.append(
                Agent(
                    group=agent.group,
                    religiosity=max(0.01, min(0.98, religiosity)),
                    civic_identity=max(0.01, min(0.98, civic_identity)),
                    economic_identity=max(0.01, min(0.98, economic_identity)),
                    boundary=boundary,
                    tolerance=tolerance,
                )
            )

        self.agents = next_agents
        self._sort_locally(t)

    def _sort_locally(self, t: int) -> None:
        """
        Segregation vs integration swaps.

        Threat-driven agents cluster with same-group neighbours.
        High-civic agents resist segregation (de-escalation).
        """
        for _ in range(self.n_agents // 8):
            i = self.rng.randrange(self.n_agents)
            j = self.rng.randrange(self.n_agents)
            if i == j:
                continue
            ai = self.agents[i]
            aj = self.agents[j]

            neigh_i = [self.agents[k] for k in self._local_neighbours(i)]
            neigh_j = [self.agents[k] for k in self._local_neighbours(j)]

            score_i_now = sum(1 for n in neigh_i if n.group == ai.group)
            score_j_now = sum(1 for n in neigh_j if n.group == aj.group)
            score_i_swap = sum(1 for n in neigh_i if n.group == aj.group)
            score_j_swap = sum(1 for n in neigh_j if n.group == ai.group)

            segregation_gain = (score_i_swap + score_j_swap) - (score_i_now + score_j_now)

            # High-civic agents prefer diversity: they resist segregating swaps
            # and occasionally seek diversifying swaps.
            civic_avg = (ai.civic_identity + aj.civic_identity) / 2
            if segregation_gain > 0:
                # Segregating swap: high-civic agents may block it.
                if self.rng.random() < civic_avg * 0.6:
                    continue  # blocked by civic preference
                self.agents[i], self.agents[j] = self.agents[j], self.agents[i]
            elif segregation_gain < 0 and civic_avg > 0.35:
                # Diversifying swap: high-civic agents sometimes accept it.
                if self.rng.random() < civic_avg * 0.15:
                    self.agents[i], self.agents[j] = self.agents[j], self.agents[i]

    def summary(self) -> Dict[str, float]:
        counts = {g: 0 for g in self.group_params}
        relig, civic, econ = 0.0, 0.0, 0.0
        boundary_sum = 0.0
        tolerance_sum = 0.0
        activation = 0.0
        segregation_like = 0.0

        for i, a in enumerate(self.agents):
            counts[a.group] += 1
            relig += a.religiosity
            civic += a.civic_identity
            econ += a.economic_identity
            boundary_sum += a.boundary
            tolerance_sum += a.tolerance
            gp = self.group_params[a.group]
            # a_i = l_i * b_i * T_i + delta*(1-h)
            # Approximate: use boundary * religiosity as proxy for activated state.
            activation += gp["l"] * a.boundary * a.religiosity + self.delta * (1.0 - self.state_openness)
            neighbours = [self.agents[j] for j in self._local_neighbours(i)]
            same = sum(1 for n in neighbours if n.group == a.group)
            segregation_like += same / len(neighbours)

        out = {}
        for g, c in counts.items():
            out[f"share_{g}"] = c / self.n_agents
        out["avg_religiosity"] = relig / self.n_agents
        out["avg_civic_identity"] = civic / self.n_agents
        out["avg_economic_identity"] = econ / self.n_agents
        out["avg_boundary"] = boundary_sum / self.n_agents
        out["avg_tolerance"] = tolerance_sum / self.n_agents
        out["avg_activation"] = activation / self.n_agents
        out["segregation_index"] = segregation_like / self.n_agents
        return out

    def run(self, steps: int = 100) -> List[Dict[str, float]]:
        history = []
        history.append({"t": 0, **self.summary()})
        for t in range(1, steps + 1):
            self.step(t)
            history.append({"t": t, **self.summary()})
        return history


if __name__ == "__main__":
    model = ReligionIdentityABM(n_agents=1000, neighbourhood_size=24, seed=7)
    history = model.run(steps=120)

    keys = [
        "t",
        "share_Christian",
        "share_Muslim",
        "share_Jewish",
        "share_Secular",
        "avg_religiosity",
        "avg_civic_identity",
        "avg_boundary",
        "avg_tolerance",
        "avg_activation",
        "segregation_index",
    ]

    for row in history[::20]:
        print({k: round(row[k], 3) for k in keys})
