# Religion Growth + Threat Dynamics: An Agent-Based Model

## 1. Overview

This model treats religion as a structural system with two coupled dynamics: how groups grow over time, and how they behave when they coexist. It is implemented as an agent-based model (ABM) where individual agents belong to religious or secular identity groups, interact locally in spatial neighbourhoods, and update their identity saliences, group boundaries, and tolerance thresholds in response to perceived threat.

The model is deliberately simple and not calibrated to any single empirical case. Default parameters are informed by published survey data and social-psychological literature but remain toy values suitable for exploratory analysis rather than prediction.

### What makes this different

Most computational models of religious dynamics focus on either demographics (birth rates, switching) or conflict (ethnic fractionalization indices). This model integrates both into a single framework:

- **Expansion vs persistence as independent axes.** A religion can be large because it spreads easily (high expansion) or small but stable because it retains members extremely well (high persistence). These are structurally distinct mechanisms, not endpoints on a single scale.
- **Threat as an emergent property, not an input.** Conflict potential emerges from the interaction of group size, cultural distance, mixing, economic stress, and shared identity — not from any single variable.
- **Non-linear phase changes.** The system exhibits threshold behaviour: below a critical threat level, identities remain soft and groups coexist; above it, a rapid shift toward identity hardening, boundary strengthening, and spatial segregation occurs.
- **Symmetric de-escalation.** Unlike models that treat polarisation as a one-way ratchet, this framework includes empirically-grounded mechanisms by which tolerance grows, boundaries soften, and religiosity decays — creating a genuine tug-of-war between escalation and de-escalation.

## 2. Model Architecture

The model operates on two coupled layers updated at each discrete time step.

### Layer 1: Population Formation

Each group *i* has two derived capacities:

**Expansion capacity** (how well it spreads to new people):

$$E_i = p_i \cdot u_i \cdot I_i$$

where *p* = proselytising intensity, *u* = universality/cultural portability, *I* = institutional strength.

**Persistence capacity** (how well it retains members):

$$P_i = v_i + b_i + k_i + d_i$$

where *v* = vertical (intergenerational) transmission, *b* = boundary strength, *k* = kin-group embedding, *d* = diaspora portability.

**Population update:**

$$n_i(t+1) = n_i(t) + \alpha \cdot E_i \cdot (1 - n_i) + \beta \cdot P_i \cdot n_i + m_i - \gamma \cdot n_i$$

| Term | Meaning |
|------|---------|
| α · E_i · (1 − n_i) | Conversion into group (proportional to expansion capacity and available population) |
| β · P_i · n_i | Retention within group (proportional to persistence capacity and current size) |
| m_i | Net migration |
| γ · n_i | Baseline loss (secularisation, disaffiliation) |

In the ABM, these population-level equations are implemented as stochastic agent-level conversion and secularisation events.

### Layer 2: Threat and Interaction

**Perceived threat:**

$$\varphi_i(t) = \sum_{j \neq i} \frac{n_j(t) \cdot d_{ij}}{m_{ij} + \epsilon} + e + x + u - y_i$$

| Symbol | Meaning |
|--------|---------|
| n_j | Population share (local neighbourhood fraction) of out-group *j* |
| d_ij | Cultural distance between groups *i* and *j* |
| m_ij | Mixing rate (fraction of out-group contact) |
| ε | Small constant preventing division by zero (= 0.05) |
| e | Economic stress |
| x | Exogenous shock (war, migration surge, terrorist attack) |
| u | Elite/media amplification |
| y_i | Shared cross-group identity (civic + economic) |

**Phase-change function** (sigmoid threshold):

$$T_i(t) = \frac{1}{1 + \exp(-\kappa \cdot (\varphi_i(t) - \tau_i))}$$

where κ = sigmoid steepness (default 8.0) and τ_i = agent's tolerance threshold.

When φ_i < τ_i, T_i ≈ 0 (stable, soft identities). When φ_i > τ_i, T_i ≈ 1 (identity hardening, defensive behaviour).

### Identity Dynamics

Three identity saliences are updated each step and normalised to a simplex (they represent relative salience, not absolute levels):

**Religious identity:**

$$r_i(t+1) = r_i(t) + a_1 \cdot T_i - a_2 \cdot y_i - \lambda_r \cdot (1 - T_i) \cdot (r_i - \bar{r}_i)$$

The first two terms are escalation (threat increases religiosity) and dampening (shared identity reduces it). The third term is **de-escalation by mean-reversion**: when threat is low (T_i ≈ 0), religiosity decays toward a group-specific baseline r̄_i at rate λ_r.

**Civic identity:**

$$c_i(t+1) = c_i(t) + g_1 \cdot m_{ij} - g_2 \cdot T_i$$

Mixing builds civic ties; threat erodes them.

**Economic identity:**

$$e_i(t+1) = e_i(t) + e_1 \cdot (1 - e_{stress}) \cdot (1 - T_i) - e_2 \cdot T_i$$

Grows in calm, low-stress conditions; shrinks under threat.

**Boundary strength:**

$$b_i(t+1) = b_i(t) + b_1 \cdot T_i - b_2 \cdot m_{ij}$$

Threat hardens boundaries; sustained mixing softens them.

**Tolerance threshold** (de-escalation via contact learning):

$$\tau_i(t+1) = \begin{cases} \tau_i(t) + \eta \cdot m_{ij} \cdot (1 - T_i) & \text{if } m_{ij} > 0.15 \text{ and } \varphi_i < \tau_i \\ \tau_i(t) & \text{otherwise} \end{cases}$$

Tolerance grows when an agent has meaningful out-group contact (m > 0.15) and threat remains below threshold (peaceful contact condition).

### Political Activation

$$a_i(t) = l_i \cdot b_i(t) \cdot T_i(t) + \delta \cdot (1 - h)$$

where *l* = legal/public scope of religious law, *h* = state openness to pluralism, δ = activation scaling.

### Stability Condition

The system is locally stable when, for all groups *i*:

$$\sum_{j \neq i} \frac{n_j \cdot d_{ij}}{m_{ij} + \epsilon} + e + x + u \quad < \quad y_i + \tau_i$$

That is: the threat from out-group presence, distance, stress, shocks, and elite amplification must not exceed the combined buffer of shared identity and tolerance.

### Feedback Loop

```
n_i  →  φ_i  →  T_i  →  (r_i↑, b_i↑, c_i↓)
                   ↓
              m_ij decreases (segregation)
                   ↓
              φ_i increases (more threat)
```

De-escalation forces operate in the reverse direction: low T_i → tolerance grows, boundaries soften, mixing increases → φ_i decreases → T_i stays low.

### Spatial Dynamics

Agents are arranged on a ring lattice. At each step, random pairs of agents may swap positions:

- **Segregating swaps** (increases same-group neighbours) occur unless blocked by high civic identity (probability of blocking = 0.6 × c̄, where c̄ is the pair's average civic identity).
- **Diversifying swaps** (decreases same-group neighbours) occasionally occur if both agents have high civic identity (probability = 0.15 × c̄, conditional on c̄ > 0.35).

This creates a tug-of-war between threat-driven clustering and civic-identity-driven integration.

## 3. De-Escalation Mechanisms

The model includes five mechanisms that counteract escalation, each grounded in empirical social psychology:

| Mechanism | Equation term | Empirical basis |
|-----------|--------------|-----------------|
| Contact-based tolerance | τ_i += η · m · (1−T) | Pettigrew & Tropp (2006): intergroup contact reduces prejudice (meta-analytic r = −0.21 across 515 studies) |
| Religiosity mean-reversion | r_i −= λ_r · (1−T) · (r − r̄) | Voas & Chaves (2016): religious salience declines absent reinforcement; Bruce (2011) secularisation theory |
| Boundary softening | b_i −= b_2 · m | Allport (1954): sustained equal-status contact erodes in-group/out-group boundaries |
| Civic identity recovery | Shared boosts rebuild post-shock | Putnam (2007): civic trust recovers over ~20 years post-diversity shock |
| Diversity-seeking mobility | High-c agents resist segregation | Florida (2002): tolerance correlates with diverse residential choice; Schelling (1971) inverse |

## 4. Parameter Tables

### 4.1 Group Structural Parameters

All values normalised to [0, 1]. These are toy defaults for a generic Western European urban scenario.

| Parameter | Symbol | Christian | Muslim | Jewish | Secular | Source / Rationale |
|-----------|--------|-----------|--------|--------|---------|-------------------|
| Proselytising | p | 0.45 | 0.30 | 0.05 | 0.20 | Stark & Finke (2000) on conversion dynamics; Judaism as non-proselytising |
| Universality | u | 0.70 | 0.60 | 0.25 | 0.80 | Norris & Inglehart (2011) on cultural portability |
| Institutional strength | I | 0.65 | 0.70 | 0.60 | 0.30 | Comparative institutional analysis; Islam's integrated legal-religious framework |
| Vertical transmission | v | 0.55 | 0.75 | 0.85 | 0.40 | Pew (2015, 2017) retention rates by religion |
| Boundary strength | b | 0.35 | 0.70 | 0.85 | 0.20 | Endogamy rates, apostasy norms; Pew (2013) US Jewish survey |
| Kin embedding | k | 0.25 | 0.70 | 0.85 | 0.15 | Henrich (2020) kinship intensity measures |
| Diaspora portability | d | 0.40 | 0.50 | 0.80 | 0.60 | Historical diaspora persistence; Brubaker (2005) |
| Legal/public scope | l | 0.30 | 0.80 | 0.55 | 0.10 | Scope of religious law in personal/public life |
| Migration rate | m | 0.005 | 0.008 | 0.002 | 0.003 | Normalised net migration; Eurostat migration data |

**Derived capacities:**

| Group | E_i = p·u·I | P_i = v+b+k+d | Character |
|-------|-------------|----------------|-----------|
| Christian | 0.205 | 1.55 | High expansion, moderate persistence |
| Muslim | 0.126 | 2.65 | Moderate expansion, very high persistence |
| Jewish | 0.008 | 3.35 | Minimal expansion, maximal persistence |
| Secular | 0.048 | 1.35 | Low expansion, low persistence |

### 4.2 Cultural Distance Matrix

Normalised distances derived from positions on the Inglehart-Welzel cultural map (traditional/secular-rational × survival/self-expression axes) and Norris & Inglehart (2011) "Sacred and Secular" dimensions.

| | Christian | Muslim | Jewish | Secular |
|---|-----------|--------|--------|---------|
| **Christian** | 0.00 | 0.55 | 0.30 | 0.25 |
| **Muslim** | 0.55 | 0.00 | 0.50 | 0.60 |
| **Jewish** | 0.30 | 0.50 | 0.00 | 0.45 |
| **Secular** | 0.25 | 0.60 | 0.45 | 0.00 |

### 4.3 Population Dynamics Coefficients

| Parameter | Symbol | Default | Calibration basis |
|-----------|--------|---------|-------------------|
| Expansion scaling | α | 0.002 | Set so net Christian loss ≈ 0.4%/step, consistent with Pew (2015) US decline of ~1%/year |
| Persistence scaling | β | 0.001 | Retention offset; Muslim/Jewish net retention stays positive due to high P_i |
| Baseline loss rate | γ | 0.003 | Pew (2015): ~20% of US adults raised Christian leave by adulthood ≈ 0.3%/year normalised |

### 4.4 Identity Dynamics Coefficients

Escalation rates are set ~1.6× de-escalation rates, reflecting the empirical asymmetry: prejudice is easier to acquire than to reduce (Pettigrew & Tropp 2006; Stephan & Stephan 2000).

| Parameter | Symbol | Default | Role |
|-----------|--------|---------|------|
| Religiosity gain (threat) | a₁ | 0.06 | Escalation: T_i raises religious salience |
| Religiosity dampening (shared ID) | a₂ | 0.035 | De-escalation: shared identity lowers religious salience |
| Civic gain (mixing) | g₁ | 0.04 | De-escalation: intergroup contact builds civic ties |
| Civic loss (threat) | g₂ | 0.05 | Escalation: threat erodes civic identity |
| Boundary hardening (threat) | b₁ | 0.05 | Escalation: threat strengthens group boundaries |
| Boundary softening (mixing) | b₂ | 0.03 | De-escalation: sustained contact erodes boundaries |
| Economic gain (calm) | e₁ | 0.03 | Economic identity grows in stable conditions |
| Economic loss (threat) | e₂ | 0.03 | Economic identity shrinks under threat |

### 4.5 De-Escalation Parameters

| Parameter | Symbol | Default | Empirical basis |
|-----------|--------|---------|----------------|
| Tolerance learning rate | η | 0.006 | Pettigrew & Tropp (2006): 5–8% attitude shift/year of contact (Boisjoly et al. 2006); normalised to per-step rate |
| Religiosity decay rate | λ_r | 0.015 | Voas & Chaves (2016): generational decline ≈ 1–2%/year absent reinforcement; full decay over ~40–60 calm steps |
| Civic recovery time | — | 60 steps | Putnam (2007): ~20 years for civic trust recovery post-diversity shock |

### 4.6 Environment and Scenario Parameters

| Parameter | Symbol | Default | Notes |
|-----------|--------|---------|-------|
| Economic stress (baseline) | e | 0.12 | Grows to 0.20 over 80 steps (structural trend) |
| Shock magnitude | x | 0.20 | Active during shock window only |
| Shock window | — | t=40–55 | 15-step exogenous shock period |
| Elite amplification | u | 0.08 | Peaks during shock, fades over 30 steps post-shock |
| State openness | h | 0.60 | Pluralism level; affects political activation |
| Shared civic boost | — | 0.58 | Drops to 0.46 during shock, recovers over 60 steps |
| Shared economic boost | — | 0.45 | Drops to 0.35 during shock, recovers over 60 steps |
| Sigmoid steepness | κ | 8.0 | Controls sharpness of phase transition |

### 4.7 Initial Identity Distributions

Informed by World Values Survey wave 7 (2017–2022) distributions of "importance of religion in your life" and "national pride" responses.

| Group | Religiosity range | Civic range | Economic range |
|-------|------------------|-------------|----------------|
| Christian | [0.35, 0.60] | [0.20, 0.55] | [0.15, 0.45] |
| Muslim | [0.35, 0.70] | [0.20, 0.55] | [0.15, 0.45] |
| Jewish | [0.35, 0.60] | [0.20, 0.55] | [0.15, 0.45] |
| Secular | [0.10, 0.28] | [0.45, 0.75] | [0.30, 0.55] |

Values are normalised to a simplex after drawing.

## 5. Calibration Strategy

For researchers wishing to calibrate the model to a specific empirical case:

1. **Fix observable parameters** from census and survey data: initial population shares, conversion/retention rates, identity salience distributions.
2. **Constrain escalation/de-escalation ratios** using the contact hypothesis literature: boundary softening should be approximately 40–60% the rate of boundary hardening, based on the meta-analytic asymmetry in Pettigrew & Tropp (2006).
3. **Fit remaining parameters via Approximate Bayesian Computation (ABC)**: run the model with sampled parameter sets, compare output trajectories to observed time-series (e.g. Pew 2007→2014→2021 US Religious Landscape data), retain parameter sets that reproduce trends within tolerance bands.
4. **Sensitivity analysis**: vary each parameter ±20% to identify which parameters the model is most sensitive to. Prioritise empirical grounding for high-sensitivity parameters.

## 6. Usage

```python
from religion_identity_abm import ReligionIdentityABM

model = ReligionIdentityABM(
    n_agents=1000,
    neighbourhood_size=24,
    seed=7,
    shock_start=40,
    shock_end=55,
)
history = model.run(steps=120)

# Each entry in history is a dict with group shares, mean identities, etc.
for row in history[::20]:
    print(row)
```

To run with custom group parameters or cultural distances, pass them to the constructor:

```python
model = ReligionIdentityABM(
    group_params=my_custom_params,
    cultural_distance=my_distance_matrix,
    initial_shares=my_shares,
)
```

## 7. References

- Allport, G. W. (1954). *The Nature of Prejudice*. Addison-Wesley.
- Boisjoly, J., Duncan, G. J., Kremer, M., Levy, D. M., & Eccles, J. (2006). Empathy or antipathy? The impact of diversity. *American Economic Review*, 96(5), 1890–1905.
- Bruce, S. (2011). *Secularization: In Defence of an Unfashionable Theory*. Oxford University Press.
- Brubaker, R. (2005). The 'diaspora' diaspora. *Ethnic and Racial Studies*, 28(1), 1–19.
- Florida, R. (2002). *The Rise of the Creative Class*. Basic Books.
- Henrich, J. (2020). *The WEIRDest People in the World*. Farrar, Straus and Giroux.
- Norris, P., & Inglehart, R. (2011). *Sacred and Secular: Religion and Politics Worldwide* (2nd ed.). Cambridge University Press.
- Pettigrew, T. F., & Tropp, L. R. (2006). A meta-analytic test of intergroup contact theory. *Journal of Personality and Social Psychology*, 90(5), 751–783.
- Pew Research Center (2013). *A Portrait of Jewish Americans*. Washington, DC.
- Pew Research Center (2015). *America's Changing Religious Landscape*. Washington, DC.
- Pew Research Center (2017). *The Changing Global Religious Landscape*. Washington, DC.
- Putnam, R. D. (2007). E Pluribus Unum: Diversity and community in the twenty-first century. *Scandinavian Political Studies*, 30(2), 137–174.
- Schelling, T. C. (1971). Dynamic models of segregation. *Journal of Mathematical Sociology*, 1(2), 143–186.
- Stark, R., & Finke, R. (2000). *Acts of Faith: Explaining the Human Side of Religion*. University of California Press.
- Stephan, W. G., & Stephan, C. W. (2000). An integrated threat theory of prejudice. In S. Oskamp (Ed.), *Reducing Prejudice and Discrimination* (pp. 23–45). Lawrence Erlbaum.
- Voas, D., & Chaves, M. (2016). Is the United States a counterexample to the secularization thesis? *American Journal of Sociology*, 121(5), 1517–1556.
- World Values Survey (2022). *Wave 7 (2017–2022)*. www.worldvaluessurvey.org.
