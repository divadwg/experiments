"""
Religion Growth + Threat Dynamics: Agent-Based Model

An agent-based model of religious group interaction implementing a two-layer
framework: population formation (expansion vs persistence) and threat-driven
identity dynamics with symmetric de-escalation.

See README.md for full model documentation, equations, and parameter sources.
"""

import random
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple


@dataclass
class Agent:
    group: str
    religiosity: float          # r_i: religious identity salience [0,1]
    civic_identity: float       # c_i: civic/national identity salience [0,1]
    economic_identity: float    # e_i: economic/project identity salience [0,1]
    boundary: float             # b_i: group boundary strength [0,1]
    tolerance: float            # tau_i: threat threshold before defensive reaction [0,1]


# ---------------------------------------------------------------------------
# Default group structural parameters
#
# Sources and rationale for each parameter documented in README.md Section 4.
# All values are normalised to [0, 1].
# ---------------------------------------------------------------------------

DEFAULT_GROUP_PARAMS: Dict[str, Dict[str, float]] = {
    # Christianity: high expansion (global missions, institutional reach),
    # moderate persistence (lower endogamy, weaker legal scope in secular states).
    # Pew 2015 switching data: ~20% retention loss in US per generation.
    "Christian": {
        "p": 0.45,   # proselytising intensity
        "u": 0.70,   # universality / cultural portability
        "I": 0.65,   # institutional strength
        "v": 0.55,   # vertical (intergenerational) transmission
        "b": 0.35,   # boundary strength (endogamy, apostasy norms)
        "k": 0.25,   # kin-group embedding
        "d": 0.40,   # diaspora portability
        "l": 0.30,   # legal/public scope of religious law
        "m": 0.005,  # net migration rate (normalised)
    },
    # Islam: strong on both axes. High vertical transmission (endogamy norms,
    # apostasy taboo), comprehensive legal scope (sharia in personal law).
    # Pew 2017 projection: highest retention rate of major religions (~93%).
    "Muslim": {
        "p": 0.30,
        "u": 0.60,
        "I": 0.70,
        "v": 0.75,
        "b": 0.70,
        "k": 0.70,
        "d": 0.50,
        "l": 0.80,
        "m": 0.008,
    },
    # Judaism: minimal expansion (non-proselytising), maximal persistence
    # (endogamy, matrilineal descent, dense kin networks, diaspora cohesion).
    # Pew 2013 US Jewish survey: ~70% in-marriage rate for Orthodox.
    "Jewish": {
        "p": 0.05,
        "u": 0.25,
        "I": 0.60,
        "v": 0.85,
        "b": 0.85,
        "k": 0.85,
        "d": 0.80,
        "l": 0.55,
        "m": 0.002,
    },
    # Secular/unaffiliated: grows via cultural diffusion rather than active
    # proselytising; low persistence (no endogamy norms, weak vertical
    # transmission). Pew 2015: fastest-growing "group" in US via disaffiliation.
    "Secular": {
        "p": 0.20,
        "u": 0.80,
        "I": 0.30,
        "v": 0.40,
        "b": 0.20,
        "k": 0.15,
        "d": 0.60,
        "l": 0.10,
        "m": 0.003,
    },
}

# ---------------------------------------------------------------------------
# Default cultural distance matrix
#
# Derived from Inglehart-Welzel cultural map positions and Norris-Inglehart
# (2011) Sacred and Secular dimensions. Values represent normalised distance
# on the traditional/secular-rational and survival/self-expression axes.
# ---------------------------------------------------------------------------

DEFAULT_CULTURAL_DISTANCE: Dict[Tuple[str, str], float] = {
    ("Christian", "Muslim"):  0.55,  # Moderate-high: shared Abrahamic root but divergent legal/social norms
    ("Christian", "Jewish"):  0.30,  # Moderate-low: shared scriptural heritage, cultural overlap in West
    ("Christian", "Secular"): 0.25,  # Low-moderate: secularism emerged from Christian-majority societies
    ("Muslim", "Jewish"):     0.50,  # Moderate: Abrahamic but high political tension, divergent practice
    ("Muslim", "Secular"):    0.60,  # High: strongest normative gap (Norris & Inglehart 2011, ch. 7)
    ("Jewish", "Secular"):    0.45,  # Moderate: high secular-Jewish overlap but Orthodox-secular gap
}

# ---------------------------------------------------------------------------
# Default initial population shares
#
# Loosely based on a Western European urban scenario. Not calibrated to any
# single city. Adjust for specific case studies.
# ---------------------------------------------------------------------------

DEFAULT_INITIAL_SHARES: Dict[str, float] = {
    "Christian": 0.42,
    "Muslim":    0.16,
    "Jewish":    0.03,
    "Secular":   0.39,
}


class ReligionIdentityABM:
    """
    Agent-based model implementing the Religion Growth + Threat Dynamics
    framework.

    Two layers:
      Layer 1 - Population formation: groups grow via expansion (E = p*u*I)
                and persist via retention (P = v+b+k+d). Conversion and
                secularisation shift agents between groups.
      Layer 2 - Threat / interaction: perceived threat phi drives a sigmoid
                phase-change T. Above threshold, identity hardens, boundaries
                rise, mixing falls. Below threshold, de-escalation forces
                soften identity, rebuild civic ties, and increase tolerance.

    De-escalation mechanisms:
      1. Contact-based tolerance learning (Pettigrew & Tropp 2006)
      2. Civic/economic identity recovery post-shock
      3. Religiosity mean-reversion absent sustained threat
      4. Boundary softening from sustained intergroup mixing
      5. Diversity-seeking residential mobility by high-civic agents
    """

    def __init__(
        self,
        n_agents: int = 800,
        neighbourhood_size: int = 20,
        seed: int = 42,
        shock_start: int = 40,
        shock_end: int = 55,
        group_params: Dict[str, Dict[str, float]] | None = None,
        cultural_distance: Dict[Tuple[str, str], float] | None = None,
        initial_shares: Dict[str, float] | None = None,
    ):
        self.rng = random.Random(seed)
        self.n_agents = n_agents
        self.neighbourhood_size = neighbourhood_size
        self.shock_start = shock_start
        self.shock_end = shock_end

        self.group_params = group_params or DEFAULT_GROUP_PARAMS
        self.initial_shares = initial_shares or DEFAULT_INITIAL_SHARES

        # Derived capacities: E_i = p_i * u_i * I_i,  P_i = v_i + b_i + k_i + d_i
        self.expansion: Dict[str, float] = {}
        self.persistence: Dict[str, float] = {}
        for g, p in self.group_params.items():
            self.expansion[g] = p["p"] * p["u"] * p["I"]
            self.persistence[g] = p["v"] + p["b"] + p["k"] + p["d"]

        # Build symmetric cultural distance matrix.
        self.distance: Dict[Tuple[str, str], float] = {}
        raw_dist = cultural_distance or DEFAULT_CULTURAL_DISTANCE
        groups = list(self.group_params.keys())
        for g1 in groups:
            for g2 in groups:
                if g1 == g2:
                    self.distance[(g1, g2)] = 0.0
                else:
                    key = tuple(sorted((g1, g2)))
                    self.distance[(g1, g2)] = raw_dist.get(key, 0.5)

        # ---------------------------------------------------------------
        # Population dynamics coefficients
        #
        # Calibrated so that net Christian loss ≈ 0.4%/step (matching Pew
        # 2007-2021 US decline of ~1%/year over ~15 years compressed to
        # ~120 steps). Muslim and Jewish net retention stays positive due
        # to high P_i.
        #
        # alpha * E_christian * (1 - 0.42) ≈ 0.002 * 0.205 * 0.58 ≈ 0.00024
        # beta  * P_christian * 0.42       ≈ 0.001 * 1.55  * 0.42 ≈ 0.00065
        # gamma * 0.42                     ≈ 0.003 * 0.42         ≈ 0.00126
        # net ≈ 0.00024 + 0.00065 - 0.00126 ≈ -0.00037 (≈ -0.4%/step)
        # ---------------------------------------------------------------
        self.alpha = 0.002          # expansion scaling
        self.beta  = 0.001          # persistence scaling
        self.gamma = 0.003          # baseline loss/secularisation rate

        # ---------------------------------------------------------------
        # Environment variables (exogenous, updated each step)
        # ---------------------------------------------------------------
        self.economic_stress = 0.12         # e: baseline economic stress [0,1]
        self.shock = 0.0                    # x: exogenous shock magnitude
        self.elite_amplification = 0.0      # u: media/elite threat amplification
        self.state_openness = 0.60          # h: state openness to pluralism [0,1]
        self.shared_civic_boost = 0.58      # institutional civic trust multiplier
        self.shared_economic_boost = 0.45   # shared economic project multiplier

        # ---------------------------------------------------------------
        # Identity dynamics coefficients
        #
        # Escalation rates (a1, g2, b1) set ~1.6x de-escalation rates
        # (a2, g1, b2), reflecting the asymmetry in Pettigrew & Tropp
        # (2006): prejudice is easier to acquire than to reduce (meta-
        # analytic r = -0.21 for contact effects vs larger effects for
        # threat manipulations in Stephan & Stephan 2000).
        # ---------------------------------------------------------------
        self.a1 = 0.06             # religiosity gain from threat T_i
        self.a2 = 0.035            # religiosity dampening from shared identity y_i
        self.g1 = 0.04             # civic identity gain from mixing m_ij
        self.g2 = 0.05             # civic identity loss from threat T_i
        self.b1 = 0.05             # boundary hardening from threat T_i
        self.b2 = 0.03             # boundary softening from mixing m_ij

        # Economic identity dynamics.
        self.e1 = 0.03             # economic identity gain in calm * low-stress
        self.e2 = 0.03             # economic identity loss from threat T_i

        # ---------------------------------------------------------------
        # De-escalation parameters
        #
        # tolerance_learning_rate: derived from Pettigrew & Tropp (2006)
        #   meta-analysis of 515 studies. Average contact effect r ≈ -0.21
        #   on prejudice. In longitudinal designs (Boisjoly et al. 2006),
        #   ~5-8% attitude shift per year of sustained contact. Normalised
        #   to per-step rate assuming ~120 steps ≈ 30 years.
        #
        # religiosity_decay: reflects secularisation theory (Bruce 2011,
        #   Voas & Chaves 2016) that religious salience declines absent
        #   reinforcement. Rate set so that full decay from peak to
        #   baseline takes ~40-60 calm steps.
        #
        # civic_recovery_time: post-crisis institutional rebuilding.
        #   Putnam (2007) estimates ~20 years for civic trust recovery
        #   after diversity shocks; mapped to ~60 steps.
        # ---------------------------------------------------------------
        self.tolerance_learning_rate = 0.006
        self.religiosity_decay = 0.015
        self.civic_recovery_time = 60       # steps for full civic boost recovery

        # Sigmoid steepness for phase-change function.
        self.sigmoid_k = 8.0

        # Political activation.
        self.delta = 0.03           # activation from low state openness

        self.agents: List[Agent] = []
        self._init_agents()

    # -------------------------------------------------------------------
    # Initialisation
    # -------------------------------------------------------------------

    def _init_agents(self) -> None:
        counts = {g: int(self.n_agents * s) for g, s in self.initial_shares.items()}
        # Assign remainder to largest residual group.
        remainder_group = max(self.initial_shares, key=self.initial_shares.get)
        counts[remainder_group] += self.n_agents - sum(counts.values())

        for group, count in counts.items():
            gp = self.group_params[group]
            for _ in range(count):
                # Initial identity saliences drawn from group-specific ranges.
                # Ranges informed by World Values Survey wave 7 (2017-2022):
                #   "importance of religion" and "national pride" distributions.
                if group == "Secular":
                    religiosity = self.rng.uniform(0.10, 0.28)
                    civic_identity = self.rng.uniform(0.45, 0.75)
                    economic_identity = self.rng.uniform(0.30, 0.55)
                else:
                    religiosity = self.rng.uniform(
                        0.35, 0.70 if group == "Muslim" else 0.60
                    )
                    civic_identity = self.rng.uniform(0.20, 0.55)
                    economic_identity = self.rng.uniform(0.15, 0.45)

                # Normalise to simplex (identities as salience shares).
                total = religiosity + civic_identity + economic_identity
                religiosity /= total
                civic_identity /= total
                economic_identity /= total

                # Agent-level boundary: group baseline ± noise.
                boundary = gp["b"] + self.rng.uniform(-0.05, 0.05)
                boundary = max(0.05, min(0.95, boundary))

                # Tolerance: higher baseline for low-boundary groups.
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

    # -------------------------------------------------------------------
    # Helper functions
    # -------------------------------------------------------------------

    def _shared_identity(self, a: Agent, b: Agent) -> float:
        """Shared cross-group identity y_i: weighted minimum of civic and
        economic saliences, scaled by institutional trust multipliers."""
        civic = min(a.civic_identity, b.civic_identity) * self.shared_civic_boost
        econ = min(a.economic_identity, b.economic_identity) * self.shared_economic_boost
        return civic + econ

    def _local_neighbours(self, i: int) -> List[int]:
        """Ring-lattice neighbourhood of fixed size."""
        half = self.neighbourhood_size // 2
        idxs = []
        for d in range(1, half + 1):
            idxs.append((i - d) % self.n_agents)
            idxs.append((i + d) % self.n_agents)
        return idxs

    def _mixing_rate(self, agent: Agent, neighbours: List[Agent]) -> float:
        """Local mixing m_ij: fraction of out-group neighbours."""
        if not neighbours:
            return 0.0
        outgroup = sum(1 for n in neighbours if n.group != agent.group)
        return outgroup / len(neighbours)

    # -------------------------------------------------------------------
    # Environment update
    # -------------------------------------------------------------------

    def _update_environment(self, t: int) -> None:
        # Economic stress builds over time (structural trend).
        self.economic_stress = 0.12 + 0.08 * min(1.0, t / 80)

        # Exogenous shock window.
        self.shock = 0.20 if self.shock_start <= t < self.shock_end else 0.0

        # Elite amplification: rises during shock, fades over ~30 steps after.
        if self.shock_start <= t < self.shock_end:
            self.elite_amplification = 0.08
        elif t >= self.shock_end:
            fade = min(1.0, (t - self.shock_end) / 30)
            self.elite_amplification = 0.08 * (1.0 - fade)
        else:
            self.elite_amplification = 0.0

        # Shared identity multipliers: erode during shock, recover after.
        if t < self.shock_start:
            self.shared_civic_boost = 0.58
            self.shared_economic_boost = 0.45
        elif t < self.shock_end:
            self.shared_civic_boost = 0.46
            self.shared_economic_boost = 0.35
        else:
            # DE-ESCALATION: gradual recovery (Putnam 2007).
            recovery = min(1.0, (t - self.shock_end) / self.civic_recovery_time)
            self.shared_civic_boost = 0.46 + recovery * (0.58 - 0.46)
            self.shared_economic_boost = 0.35 + recovery * (0.45 - 0.35)

    # -------------------------------------------------------------------
    # Threat computation (Layer 2)
    # -------------------------------------------------------------------

    def _compute_threat(self, agent: Agent, neighbours: List[Agent]) -> float:
        """
        phi_i = sum_j(n_j * d_ij / (m_ij + eps)) + e + x + u - y_i

        Local approximation: n_j = neighbourhood fraction of group j,
        m_ij = local out-group mixing rate.
        """
        if not neighbours:
            return 0.0

        eps = 0.05
        mixing = self._mixing_rate(agent, neighbours)
        avg_shared = (
            sum(self._shared_identity(agent, n) for n in neighbours) / len(neighbours)
        )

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

    # -------------------------------------------------------------------
    # Main step
    # -------------------------------------------------------------------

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
            avg_shared = (
                sum(self._shared_identity(agent, n) for n in neighbours)
                / len(neighbours)
            )

            # --- Threat and phase change ---
            phi = self._compute_threat(agent, neighbours)
            T_i = 1.0 / (1.0 + math.exp(-self.sigmoid_k * (phi - agent.tolerance)))
            calm = 1.0 - T_i

            # --- Identity dynamics ---

            # Religiosity: r_i += a1*T_i - a2*y_i - decay*(r_i - baseline)*calm
            religiosity = agent.religiosity
            religiosity += self.a1 * T_i
            religiosity -= self.a2 * avg_shared
            r_baseline = 0.18 if agent.group == "Secular" else 0.40
            religiosity -= self.religiosity_decay * calm * (agent.religiosity - r_baseline)

            # Civic identity: c_i += g1*m_ij - g2*T_i
            civic_identity = agent.civic_identity
            civic_identity += self.g1 * mixing
            civic_identity -= self.g2 * T_i

            # Economic identity: grows in calm low-stress, shrinks under threat.
            economic_identity = agent.economic_identity
            economic_identity += self.e1 * (1.0 - self.economic_stress) * calm
            economic_identity -= self.e2 * T_i

            # Boundary: b_i += b1*T_i - b2*m_ij
            boundary = agent.boundary
            boundary += self.b1 * T_i
            boundary -= self.b2 * mixing
            boundary = max(0.05, min(0.95, boundary))

            # Tolerance: learns from peaceful mixed contact (Pettigrew & Tropp).
            if mixing > 0.15 and phi < agent.tolerance:
                tolerance = agent.tolerance + self.tolerance_learning_rate * mixing * calm
            else:
                tolerance = agent.tolerance
            tolerance = max(0.10, min(0.95, tolerance))

            # --- Population dynamics (Layer 1) ---

            # Conversion: secular agents may join expanding groups.
            if agent.group == "Secular":
                group_counts: Dict[str, int] = {}
                for n in neighbours:
                    if n.group != "Secular":
                        group_counts[n.group] = group_counts.get(n.group, 0) + 1
                if group_counts:
                    dominant = max(group_counts, key=group_counts.get)
                    n_j = group_counts[dominant] / len(neighbours)
                    E_dom = self.expansion[dominant]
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

            # Secularisation: retention (beta*P_i) vs loss (gamma), modulated
            # by shared identity and boundary permeability.
            if agent.group != "Secular":
                P_i = self.persistence[agent.group]
                net_loss = max(0.0, self.gamma - self.beta * P_i)
                net_loss += 0.008 * avg_shared * (1.0 - boundary)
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

            # Normalise identity saliences to simplex.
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
        self._sort_locally()

    # -------------------------------------------------------------------
    # Spatial sorting (segregation / integration dynamics)
    # -------------------------------------------------------------------

    def _sort_locally(self) -> None:
        """Pairwise swap mechanism for spatial sorting.

        Threat-driven agents cluster with same-group neighbours (segregation).
        High-civic agents resist segregating swaps and occasionally accept
        diversifying swaps (de-escalation via integration preference).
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
            civic_avg = (ai.civic_identity + aj.civic_identity) / 2

            if segregation_gain > 0:
                # Segregating swap: high-civic agents may block.
                if self.rng.random() < civic_avg * 0.6:
                    continue
                self.agents[i], self.agents[j] = self.agents[j], self.agents[i]
            elif segregation_gain < 0 and civic_avg > 0.35:
                # Diversifying swap: high-civic agents occasionally accept.
                if self.rng.random() < civic_avg * 0.15:
                    self.agents[i], self.agents[j] = self.agents[j], self.agents[i]

    # -------------------------------------------------------------------
    # Summary statistics
    # -------------------------------------------------------------------

    def summary(self) -> Dict[str, float]:
        counts = {g: 0 for g in self.group_params}
        relig, civic, econ = 0.0, 0.0, 0.0
        boundary_sum, tolerance_sum = 0.0, 0.0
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
            # Political activation: a_i = l_i * b_i * r_i + delta * (1 - h)
            activation += gp["l"] * a.boundary * a.religiosity + self.delta * (1.0 - self.state_openness)

            neighbours = [self.agents[j] for j in self._local_neighbours(i)]
            same = sum(1 for n in neighbours if n.group == a.group)
            segregation_like += same / len(neighbours)

        n = self.n_agents
        out = {}
        for g, c in counts.items():
            out[f"share_{g}"] = c / n
        out["avg_religiosity"] = relig / n
        out["avg_civic_identity"] = civic / n
        out["avg_economic_identity"] = econ / n
        out["avg_boundary"] = boundary_sum / n
        out["avg_tolerance"] = tolerance_sum / n
        out["avg_activation"] = activation / n
        out["segregation_index"] = segregation_like / n
        return out

    def run(self, steps: int = 100) -> List[Dict[str, float]]:
        history = [{"t": 0, **self.summary()}]
        for t in range(1, steps + 1):
            self.step(t)
            history.append({"t": t, **self.summary()})
        return history


# -----------------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------------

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
