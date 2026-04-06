import random
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple


@dataclass
class Agent:
    group: str
    religiosity: float          # religious identity salience
    civic_identity: float       # shared civic identity salience
    economic_identity: float    # shared economic/project identity salience
    tolerance: float            # threshold before defensive reaction


class ReligionIdentityABM:
    """
    Toy agent-based model of interacting identity groups.

    It is deliberately simple and not calibrated to real-world data.

    Main ideas:
    - Agents belong to groups with different structural parameters.
    - Agents interact locally in neighbourhoods.
    - Threat rises with exposure to culturally distant out-groups,
      low shared identity, economic stress, and shocks.
    - When perceived threat exceeds tolerance, agents harden religious identity
      and reduce cross-group mixing.
    - Strong civic/economic identity dampens threat.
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

        # Group structural parameters: toy values only.
        # p = proselytising / outward attraction
        # v = vertical transmission / persistence
        # b = boundary strength
        # l = legal/public scope
        # k = kin embedding
        self.group_params: Dict[str, Dict[str, float]] = {
            "Christian": {"p": 0.45, "v": 0.55, "b": 0.35, "l": 0.30, "k": 0.25},
            "Muslim": {"p": 0.30, "v": 0.75, "b": 0.70, "l": 0.80, "k": 0.70},
            "Jewish": {"p": 0.05, "v": 0.85, "b": 0.85, "l": 0.55, "k": 0.85},
            "Secular": {"p": 0.20, "v": 0.40, "b": 0.20, "l": 0.10, "k": 0.15},
        }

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

        # Environment variables, changed over time.
        self.economic_stress = 0.12
        self.shared_civic_boost = 0.58
        self.shared_economic_boost = 0.45
        self.shock = 0.0

        self.agents: List[Agent] = []
        self._init_agents()

    def _init_agents(self) -> None:
        # Initial composition: toy shares.
        shares = {
            "Christian": 0.42,
            "Muslim": 0.16,
            "Jewish": 0.03,
            "Secular": 0.39,
        }
        counts = {g: int(self.n_agents * s) for g, s in shares.items()}
        counts["Secular"] += self.n_agents - sum(counts.values())

        for group, count in counts.items():
            p = self.group_params[group]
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

                tolerance = self.rng.uniform(0.35, 0.70) - 0.15 * p["b"]
                tolerance = max(0.10, min(0.95, tolerance))

                self.agents.append(
                    Agent(
                        group=group,
                        religiosity=religiosity,
                        civic_identity=civic_identity,
                        economic_identity=economic_identity,
                        tolerance=tolerance,
                    )
                )
        self.rng.shuffle(self.agents)

    def _shared_identity(self, a: Agent, b: Agent) -> float:
        civic = min(a.civic_identity, b.civic_identity) * self.shared_civic_boost
        econ = min(a.economic_identity, b.economic_identity) * self.shared_economic_boost
        return civic + econ

    def _local_neighbours(self, i: int) -> List[int]:
        # Ring-lattice neighbourhood.
        half = self.neighbourhood_size // 2
        idxs = []
        for d in range(1, half + 1):
            idxs.append((i - d) % self.n_agents)
            idxs.append((i + d) % self.n_agents)
        return idxs

    def _update_environment(self, t: int) -> None:
        # Stress builds slightly over time; shock window intensifies it.
        self.economic_stress = 0.12 + 0.08 * min(1.0, t / 80)
        self.shock = 0.20 if self.shock_start <= t < self.shock_end else 0.0

        # Shared identity weakens somewhat under prolonged shock.
        if t < self.shock_start:
            self.shared_civic_boost = 0.58
            self.shared_economic_boost = 0.45
        else:
            self.shared_civic_boost = 0.46
            self.shared_economic_boost = 0.35

    def step(self, t: int) -> None:
        self._update_environment(t)
        next_agents: List[Agent] = []

        for i, agent in enumerate(self.agents):
            neighbours = [self.agents[j] for j in self._local_neighbours(i)]
            if not neighbours:
                next_agents.append(agent)
                continue

            exposure = 0.0
            outgroup_count = 0
            for other in neighbours:
                if other.group != agent.group:
                    outgroup_count += 1
                    exposure += self.distance[(agent.group, other.group)]
                    exposure -= 0.60 * self._shared_identity(agent, other)

            exposure /= max(1, len(neighbours))
            exposure += self.economic_stress + self.shock
            exposure = max(0.0, exposure)

            params = self.group_params[agent.group]
            threshold = agent.tolerance
            defensive = 1.0 / (1.0 + math.exp(-8.0 * (exposure - threshold)))

            # Update identities.
            religiosity = agent.religiosity + 0.10 * defensive + 0.04 * params["b"]
            civic_identity = agent.civic_identity + 0.04 * (1.0 - defensive) - 0.05 * defensive
            economic_identity = agent.economic_identity + 0.03 * (1.0 - self.economic_stress) - 0.03 * defensive

            # Mild outward attraction into more proselytising groups if agent is secular and surrounded.
            if agent.group == "Secular":
                counts: Dict[str, int] = {"Christian": 0, "Muslim": 0, "Jewish": 0}
                for other in neighbours:
                    if other.group in counts:
                        counts[other.group] += 1
                dominant = max(counts, key=counts.get)
                dominant_strength = counts[dominant] / len(neighbours)
                if dominant_strength > 0.55:
                    dp = self.group_params[dominant]["p"]
                    if self.rng.random() < 0.015 * dp * dominant_strength * (1.0 - agent.religiosity):
                        agent = Agent(
                            group=dominant,
                            religiosity=max(0.35, religiosity),
                            civic_identity=max(0.10, civic_identity),
                            economic_identity=max(0.10, economic_identity),
                            tolerance=agent.tolerance,
                        )
                        params = self.group_params[agent.group]

            # Mild drift toward secular under high shared identity and low boundaries.
            if agent.group != "Secular":
                avg_shared = sum(self._shared_identity(agent, other) for other in neighbours) / len(neighbours)
                secular_pull = 0.012 * avg_shared * (1.0 - params["b"])
                if self.rng.random() < secular_pull:
                    agent = Agent(
                        group="Secular",
                        religiosity=min(0.28, religiosity),
                        civic_identity=max(0.35, civic_identity + 0.12),
                        economic_identity=max(0.20, economic_identity + 0.05),
                        tolerance=agent.tolerance + 0.05,
                    )

            total = religiosity + civic_identity + economic_identity
            religiosity /= total
            civic_identity /= total
            economic_identity /= total

            # Strong threat reduces mixing: occasional local sorting.
            # Agents above defensive threshold try to swap toward same-group clusters.
            next_agents.append(
                Agent(
                    group=agent.group,
                    religiosity=max(0.01, min(0.98, religiosity)),
                    civic_identity=max(0.01, min(0.98, civic_identity)),
                    economic_identity=max(0.01, min(0.98, economic_identity)),
                    tolerance=agent.tolerance,
                )
            )

        self.agents = next_agents
        self._sort_locally_under_threat()

    def _sort_locally_under_threat(self) -> None:
        # Simple segregation mechanism: some agents swap with random others to cluster by group.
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

            if (score_i_swap + score_j_swap) > (score_i_now + score_j_now):
                self.agents[i], self.agents[j] = self.agents[j], self.agents[i]

    def summary(self) -> Dict[str, float]:
        counts = {g: 0 for g in self.group_params}
        relig, civic, econ = 0.0, 0.0, 0.0
        activation = 0.0
        segregation_like = 0.0

        for i, a in enumerate(self.agents):
            counts[a.group] += 1
            relig += a.religiosity
            civic += a.civic_identity
            econ += a.economic_identity
            gp = self.group_params[a.group]
            activation += gp["l"] * gp["b"] * a.religiosity
            neighbours = [self.agents[j] for j in self._local_neighbours(i)]
            same = sum(1 for n in neighbours if n.group == a.group)
            segregation_like += same / len(neighbours)

        out = {}
        for g, c in counts.items():
            out[f"share_{g}"] = c / self.n_agents
        out["avg_religiosity"] = relig / self.n_agents
        out["avg_civic_identity"] = civic / self.n_agents
        out["avg_economic_identity"] = econ / self.n_agents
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

    # Print a compact table every 20 steps.
    keys = [
        "t",
        "share_Christian",
        "share_Muslim",
        "share_Jewish",
        "share_Secular",
        "avg_religiosity",
        "avg_civic_identity",
        "avg_activation",
        "segregation_index",
    ]

    for row in history[::20]:
        print({k: round(row[k], 3) for k in keys})
