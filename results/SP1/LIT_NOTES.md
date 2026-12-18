# SP1 Part L — literature grounding

Web access **was** available this session. Each source below carries its
verification level: **[primary-full]** = full text fetched and read this
session; **[primary-abstract]** = official abstract page fetched;
**[secondary-faithful]** = primary unreachable, content taken from a
fetched presentation that reproduces the definitions/theorems verbatim;
**[search-summary]** = only a search engine's summary was obtained.
Nothing below is from recall. Two fetch attempts (jair.org article page,
ar5iv Bowling mirror) were declined in-session; both sources were
obtained by other routes, noted in place.

---

## 1. Ng, Harada & Russell 1999 — *Policy invariance under reward transformations* (ICML 1999, pp. 278–287) **[secondary-faithful]**

Primary PDF 404'd on three hosts (Berkeley ×2, IIT-M); the Stanford copy
is PostScript. Content below is extracted from a fetched lecture
presentation of the paper (Univ. of Toronto CSC2542, T. Klassen, 2016),
which reproduces the definitions and theorem statements.

**Establishes.** Potential-based shaping is defined by
F(s,a,s′) = γΦ(s′) − Φ(s) for some Φ : S → R. Theorem: "If F is a
potential-based shaping function, then every optimal policy in
M′ = ⟨S,A,T,γ,R+F⟩ will also be an optimal policy in M = ⟨S,A,T,γ,R⟩
(and vice versa)." The proof proceeds by subtracting Φ(s) from both
sides of the Bellman equation — i.e. **Q′\* = Q\* − Φ**, which is the
identity SP1's lemma rests on. Necessity is also proven: a non-potential
F admits an MDP whose optimal policies change. Near-optimal policies are
likewise preserved.

**On choosing Φ — the only selection guidance in the classical source.**
"Note that setting Φ(s) = V\*_M(s) would make V\*_M′ ≡ 0, which would
make learning easy." and "This suggests that a way to define a good
potential function might be to try to approximate V\*_M(s)."

**Leaves open.** The guidance is **architecture-blind**: approximate V\*,
with no reference to what the learner can represent or reach. Nothing in
the paper addresses function approximation, and nothing distinguishes
among potentials that approximate V\* equally well in L², which is the
axis SP1 varies.

## 2. Wiewiora 2003 — *Potential-Based Shaping and Q-Value Initialization are Equivalent* (JAIR 19:205–208) **[primary-full]**

Full text extracted locally from arXiv:1106.5267 (the jair.org page fetch
was declined; the arXiv copy is the same research note).

**Establishes.** "we prove that a reinforcement learner with initial
Q-values based on the shaping algorithm's potential function make the
same updates throughout learning as a learner receiving potential-based
shaping rewards," and that "under a broad category of policies, the
behavior of these two learners are indistinguishable." Proven for
Q-learning, extending to Sarsa/TD and eligibility traces. **The proof is
explicitly tabular** — it inducts over "the Q-table entries for s and
s′," with the two learners differing by a Q-table initialized to
Q₀(s,a) + Φ(s).

**Leaves open — and this is SP1's exact territory, named by the author.**
"For a discrete-state environment, these results imply that one should
simply initialize the learner's Q-values with the potential function…
In the case of continuous state-spaces, potential-based shaping may
still offer some benefit… **Because potential-based shaping allows any
function defined on the state space to be used as the potential
function, the method may be beneficial to an agent with a restricted
representation of state. A careful analysis of this case would be a
fruitful avenue of future research.**"

So: under tabular representation shaping buys nothing a re-initialization
could not; the open case is precisely *restricted representations*, where
the potential can supply something the learner cannot represent or reach
on its own. SP1 asks which potentials those are, and measures the ceiling.

## 3. Yang, Ajay & Agrawal 2022 — *Overcoming the Spectral Bias of Neural Value Approximation* (arXiv:2206.04672) **[primary-abstract]**

**Establishes.** Diagnoses spectral bias in neural value approximation:
"fitting high-frequency components of the value function requires
exponentially more gradient update steps than the low-frequency ones."
Fixes it with Fourier feature networks — "With just a single
line-change" — reporting faster convergence, better off-policy stability
and target-network removal. **The paper changes the network, never the
reward** (verified explicitly against the abstract page).

**Closest prior work, overlap assessed honestly.** This is the same
mechanism our program measures from the other side. Our encoding result
(RC6: adding one φ-harmonic input channel moves the constrained arms'
fitted inaccessible fraction from 0 to ≈0.96) is, in its practical form,
an instance of their insight — a Fourier-feature lift fixing a
frequency-reachability problem — specialized to a critic under an
imposed equivariance constraint. We claim no novelty for "lift the
encoding." What is not in their work: the *group*-relative version (which
harmonics are killed by an imposed invariance), the interaction with
equivariance imposition, and the reward-side lever SP1 tests.

## 4. Li & Pathak 2021 — *Functional Regularization for RL via Learned Fourier Features* (arXiv:2112.03257) **[search-summary]** % VERIFY

Only a search summary was obtained (feature-scale σ controls the
low/high-frequency trade-off; a Q-function experiment reportedly
reproduces a high-frequency ground truth that a plain MLP does not).
Listed for the author to verify before citation.

## 5. Abel, Dabney, Harutyunyan, Ho, Littman, Precup & Singh 2021 — *On the Expressivity of Markov Reward* (NeurIPS 2021, arXiv:2111.00876) **[primary-abstract]**

**Establishes.** Three notions of task — "(1) a set of acceptable
behaviors, (2) a partial ordering over behaviors, or (3) a partial
ordering over trajectories" — and the limitation that "there exist
instances of each task type that no Markov reward function can capture,"
together with polynomial-time algorithms that construct a reward when one
exists and "correctly determine when no such reward function exists."

**Leaves open.** This is an **existence** result about the task→reward
map. It says nothing about choosing among the many rewards that *do*
express a given task, and nothing about the learner.

## 6. Bowling, Martin, Abel & Dabney 2023 — *Settling the Reward Hypothesis* (ICML 2023, PMLR 202:3003–3020) **[primary-full]**

Full text fetched from a mirror (the ar5iv fetch was declined).

**Establishes.** The hypothesis holds exactly under a stated axiom set:
vNM Axioms 1–4 (completeness, transitivity, independence, continuity)
plus **Axiom 5, Temporal γ-Indifference**, "parameterized by a discount
function γ : T → [0,1] defined on transitions," which is what forces the
reward to be Markov. **Theorem 4.1:** Axioms 1–5 hold iff a Markov reward
r and discount γ representing the preferences exist, with "r is unique up
to a positive scale factor, and γ is the function for which Axiom 5 is
satisfied."

**Leaves open.** As the fetched text states, the paper "does not analyze
selection among multiple reward signals for the same goal beyond the
scale uniqueness of r."

**One reconciliation worth flagging (our inference, not either paper's
claim).** Theorem 4.1's uniqueness-up-to-scale and the existence of a
whole family of goal-equivalent potential-shaped rewards are compatible
because shaping shifts a trajectory's return by Φ(s₀), a constant only
*within* a start state: the induced preference relation over
distributions over histories is therefore not the same relation, even
though the optimal policy is preserved. Stated as a reading to check,
not as a result.

## 7. Tancik et al. 2020 — *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (arXiv:2006.10739) **[primary-abstract]**

**Establishes.** "a standard MLP fails to learn high frequencies both in
theory and in practice"; a Fourier feature mapping is shown to
"transform the effective NTK into a stationary kernel with a tunable
bandwidth," with problem-specific feature choice improving regression.

**Leaves open (for us).** The bandwidth story is isotropic and
architecture-side; it does not address which frequencies an *imposed
group-averaging operator* removes, nor the reward-side lever.

## 8. Gruver, Finzi, Goldblum & Wilson 2022 — *The Lie Derivative for Measuring Learned Equivariance* (arXiv:2210.02984) **[primary-abstract]**

**Establishes.** A Lie-derivative measure of equivariance in trained
models, applied across hundreds of CNNs/transformers/Mixers; "many
violations of equivariance can be linked to spatial aliasing in
ubiquitous network layers"; larger, more accurate models "tend to
display more equivariance, regardless of architecture."

**Relation to our instrument.** Our W2 is a finite-difference Lie
derivative of the critic along the symmetry orbit, used as a *licensed
proxy* for an exactly-computable spectral quantity (ρ = 0.98 on two
families, 0.94 on a third with a discrete-generator variant). Gruver et
al. establish the measure's value for *auditing* learned equivariance;
we additionally calibrate it against ground truth, which their setting
(no exact reference) does not permit.

---

## Closest prior work to "architecture-relative potential selection"

**Nothing found that selects a potential by what the learner's
architecture can represent or reach.** The three nearest bodies:

1. **Ng et al. 1999 — Φ ≈ V\*.** The classical selection rule, and
   architecture-blind. SP1's criterion is strictly finer: among
   potentials that are equally good V\*-approximations in L², prefer the
   one that removes the *inaccessible* band. Part 0 measures that this
   can only ever touch the action-mean component (f_V = 0.447 here).
2. **Wiewiora 2003 — restricted representations named as open.** The
   single most direct positioning statement found; SP1 is an instance of
   the "careful analysis" he calls for, with the added structure that
   the restriction is group-theoretic (an imposed invariance) rather
   than generic.
3. **Spectral-bias/Fourier-feature RL (Yang et al.; Li & Pathak).** Same
   underlying phenomenon, opposite lever (network, not reward). Our
   encoding results overlap theirs substantially and we say so; the
   reward-side question — *can shaping substitute for an encoding fix,
   and what bounds it* — is what remains.

**Searches run that returned nothing matching:** potential-based shaping
× function approximation × learnability; spectral/Fourier criteria for
choosing potentials; representability criteria for Φ. The adjacent
"spectral" shaping work is graph-Laplacian-based (e.g. Klissarov et al.
2020, reward propagation via graph convolution) — spectral in the graph
sense, not the harmonic-analysis sense, and not a selection criterion.
