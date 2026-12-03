# Design and Evaluation of Novel Adaptive Mechanisms for Spiking Neural Networks: A Comparative Study Across Neuromorphic and Biomedical Benchmarks

## Abstract

Adaptation introduces temporal state into spiking neurons, but additional adaptive mechanisms need not improve every temporal processing task. We investigate four extensions of a symplectic Euler adaptive leaky integrate-and-fire framework: activity-dependent mixing of fast and slow adaptation currents, temporal consistency regularization, independent spike feedback in two adaptation branches, and learnable activity-trace decays for dynamic thresholds. Each extension is compared with its direct parent across Spiking Heidelberg Digits with a fixed validation split (SHD*), Spiking Speech Commands (SSC), and an electrocardiogram classification task, using three matching training seeds. The evaluation combines classification accuracy and supervised cross-entropy with input statistics, temporal transformations, surrogate input sensitivities, constrained diagnostic input optimization, and computational measurements. Performance differences depend on the dataset, seed, and metric. In clean validation, learnable threshold-trace decays yield mean accuracy differences of +0.0613, +0.0134, and +0.4381 percentage points relative to dynamic thresholding on SHD*, SSC, and ECG, respectively, without establishing consistent superiority across seeds. Temporal-window permutation on SHD* and SSC substantially reduces absolute accuracy despite preserving channel event counts. Diagnostic input effects also depend strongly on which model selects the input. Reduced hidden spike counts do not consistently coincide with shorter recorded forward times. These findings support evaluating adaptation as a collection of distinct design choices whose practical effects require task-specific characterization. The analyses are exploratory and conditional on the available trained models; they do not establish causal feature mediation, independent test confirmation, or energy savings.

## 1 Introduction

Temporal processing in a spiking neural network depends on the state retained by its neurons as well as on its synaptic connections. A leaky integrate-and-fire neuron retains membrane state, while an adaptive neuron introduces additional feedback that changes its response to subsequent input. Such feedback can extend the dynamics available to a network. Adaptive spiking networks have consequently been studied for sequence learning and speech processing, including the use of slowly varying thresholds and coupled membrane–adaptation states. [Bellec et al., 2018](https://papers.neurips.cc/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html); [Bittar and Garner, 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full).

The numerical realization of those states matters. Baronig et al. examine how symplectic Euler discretization changes the stability and temporal behavior of adaptive leaky integrate-and-fire neurons, motivating SE-adLIF as the foundation of the present study. Their analysis connects adaptive dynamics with temporal processing. It leaves a separate design question: within a common SE-adLIF implementation, how do changes to adaptation mixing, branch feedback, activity-dependent thresholds, and temporal training objectives compare? [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z).

We address this question through four mechanisms with different intervention points. AMT modulates the mixture of two adaptation currents using recent layer activity. MT-TC adds an output consistency penalty during training while retaining the MT inference architecture. SA-MT separates the spike-feedback strengths of the fast and slow adaptation currents. LT-DTH learns the decay factors of the activity traces that control a dynamic threshold. Table 2 identifies the change made relative to each direct parent.

The published SE-adLIF model supplies the membrane–adaptation update order and the baseline architecture. MT and DTH are separate developments within this study built from that implementation. MT replaces the single adaptation current with fast and slow currents and learns a static neuron-wise mixture. DTH retains the single current and replaces the fixed firing threshold with a bounded, activity-dependent controller. The starting DTH threshold and zero controller gains recover the inherited dynamics under matched parameters. Figure 1 distinguishes these two developments from the four changes evaluated against them. The arrows describe model design; the comparisons use independently trained runs.

![SE-adLIF, the MT and DTH parents, and the four proposed variants](figures/01-model-lineage.png)

**Figure 1.** Development of the model families. The upper branches specify the changes from the published SE-adLIF backbone. Each lower branch identifies the controlled change tested against its direct parent.

Overall accuracy provides only part of the comparison. Two models can have similar accuracy while assigning different losses to individual inputs, and an intervention can improve a model's relative loss advantage while degrading both models' absolute performance. We therefore ask whether differences between a variant and its parent are associated with measurable input characteristics and whether those differences change under temporal rescaling, window permutation, or event deletion. The analysis also examines how the source of an optimized diagnostic input affects conclusions about relative model sensitivity.

The evaluation includes two neuromorphic speech benchmarks and a biomedical sequence task, with dataset-specific preprocessing and supervision. All principal mechanism comparisons use matching training seeds and a fixed validation cohort. Historical ordinary test scores are reported separately because those scores were observed during earlier development. This distinction limits the interpretation of the study to comparative and exploratory evidence rather than independent confirmation of hypotheses formed after development.

The contributions are:

1. Four explicit modifications to a common adaptive spiking framework, separating changes to current mixing, spike feedback, threshold-trace dynamics, and the training objective.
2. Comparisons against each mechanism's direct parent on three datasets, with accuracy, cross-entropy, parameter counts, hidden spike activity, and recorded computational cost reported as distinct outcomes.
3. An analysis connecting input statistics with paired model loss differences, complemented by temporal transformations and constrained diagnostic inputs evaluated on both models.
4. An assessment of where the evidence supports a conditional effect and where seed variation, input selection, or experimental scope prevents a general mechanism claim.

The central finding is that the consequences of added adaptation depend on the design choice and evaluation condition. The paper examines this dependence without treating a favorable score or a lower spike count as sufficient evidence of a broadly better model.

## 2 Background and Related Work

### 2.1 Adaptive spiking dynamics

Adaptive spiking neurons provide state variables beyond membrane integration. In long short-term memory spiking networks, Bellec et al. use neuronal adaptation to support computations over longer temporal dependencies. Bittar and Garner study adaptive and recurrent spiking architectures trained with surrogate gradients for speech command recognition. These studies establish relevant precedents for adaptation and spike-dependent feedback; the present comparison concerns specific changes within the SE-adLIF family rather than the introduction of adaptation itself. [Bellec et al., 2018](https://papers.neurips.cc/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html); [Bittar and Garner, 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full).

Baronig et al. study the interaction between discretization, coupled adaptive dynamics, and temporal processing. We retain their symplectic update ordering as implemented in the shared SE-adLIF baseline. Our comparison changes the feedback structure or training objective while keeping the inherited membrane integration and reset explicit. The additional nonlinear gates and traces do not inherit an analytical stability guarantee merely because the parent uses symplectic Euler discretization. [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z).

### 2.2 Multiple timescales, spike feedback, and adaptive thresholds

Learning neuronal time constants is an established approach. Fang et al. optimize membrane time constants alongside synaptic parameters, and Perez-Nieves et al. examine heterogeneous neuronal parameters in trained spiking networks. Yin et al. train internal time constants together with network weights in adaptive recurrent spiking networks for time-domain classification. These studies motivate separating what is learned from where it acts in a neuron's dynamics. [Fang et al., 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.html), [Perez-Nieves et al., 2021](https://www.nature.com/articles/s41467-021-26022-3), [Yin et al., 2021](https://www.nature.com/articles/s42256-021-00397-w).

Tiwari and Chauhan's LT-Gate preprint gives a direct precedent for mixing fast and slow states with a learned gate. Its mixing equation combines two membrane compartments using a learned neuron-specific weight. AMT uses one membrane state and mixes two adaptation currents. Its mixing weight varies within a sequence according to the difference between two traces of recent layer activity. The comparison with MT isolates this activity dependence within the same two-current parent. [Tiwari and Chauhan, 2025, Section 2.1](https://arxiv.org/html/2510.12843v1).

Zheng et al. distribute temporal filters across dendritic branches and combine their outputs at a spiking soma. That design motivates distinguishing where the timescales live. MT and AMT filter the internal adaptation drive and feed the mixed current back into a single membrane state. The AMT gate responds to the recent activity of its own layer. [Zheng et al., 2024](https://www.nature.com/articles/s41467-023-44614-z).

Mihalaş and Niebur's generalized integrate-and-fire model allows several spike-induced currents, each with its own decay and spike-triggered update. In SA-MT, the experimental change is to untie the fast and slow spike coefficients of MT while retaining the shared voltage-dependent drive and the same mixing rule. This makes the role of separate spike feedback a specific parent-controlled comparison. [Mihalaş and Niebur, 2009](https://neuroscience.jhu.edu/files2/publications_Niebur_E_nihms211651.pdf).

Teeter et al. also fit generalized LIF models with after-spike currents having separate decay and spike-triggered contributions. Their biological fitting problem provides a precedent for the independent coefficients. SA-MT tests this change on supervised tasks, retaining shared voltage coupling and the form of the MT mixture while allowing a separate slow-branch spike coefficient. [Teeter et al., 2018](https://www.nature.com/articles/s41467-017-02717-4).

Shaban et al.'s DEXAT model uses two exponential traces of a neuron's own spikes in its firing threshold. LT-DTH learns two bounded decay factors shared within a layer and applied to traces of the layer's preceding spike fraction. The traces enter the inherited DTH controller through a slow-rate deviation and the absolute difference between the fast and slow traces. This specifies both the signal that is filtered and the threshold mechanism in which the learned decays are evaluated. [Shaban et al., 2021](https://www.nature.com/articles/s41467-021-24427-8).

Dynamic time constants have also been used to improve temporal scalability by changing neuron dynamics in response to input speed. LT-DTH learns layer-level decay parameters during training and then uses them unchanged across sequences at inference. The time-varying quantities are the activities in the traces and the resulting threshold. [Hirano et al., 2026](https://www.nature.com/articles/s41598-025-34046-8).

### 2.3 Temporal objectives and distribution consistency

Temporal Efficient Training changes how supervision is applied over SNN timesteps, and Temporal Model Calibration adjusts temporal logit gradients to address temporal miscalibration. These are precedents for changing an SNN's temporal optimization behavior without defining an entirely new neuron. MT-TC instead penalizes Jensen–Shannon divergence between adjacent, overlapping windows of output probabilities, subject to label and mask eligibility. Its comparison with MT therefore includes an intentional objective difference. [Deng et al., 2022](https://openreview.net/pdf?id=_XNtisL32jv); [Yan et al., 2025](https://proceedings.mlr.press/v267/yan25c.html).

Temporal self-distillation provides a closer comparison. Zuo et al. use a longer training sequence to form an implicit temporal teacher. Sun et al. reweight teacher-based temporal alignment using confidence and inter-timestep similarity, motivated by the fact that class evidence evolves over time. Outside SNNs, R-Drop aligns outputs from two dropout realizations with bidirectional Kullback–Leibler divergence. MT-TC uses symmetric Jensen–Shannon divergence between adjacent windows of a single forward pass. Its label mask restricts comparisons to valid, same-label windows. Within those windows, consistency may still suppress useful changes in class evidence, which motivates examining window-level accuracy and CE alongside agreement. [Zuo et al., 2026](https://www.sciencedirect.com/science/article/pii/S0031320326000713), [Sun et al., 2026](https://ijcai.org/proceedings/2026/410), [Liang et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html).

Teacher-based temporal separation distills time-resolved logits with an entropy regularizer. MT-TC instead compares local probability averages from one sequence. The label eligibility rule is especially relevant to ECG, where neighboring windows may straddle a label transition. [Yu et al., 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_Temporal_Separation_with_Entropy_Regularization_for_Knowledge_Distillation_in_Spiking_CVPR_2025_paper.html).

### 2.4 Surrogate sensitivity and the scope of interpretation

SLAYER provides a precedent for propagating learning signals through spike generation. Our implementation retains a hard spike in the forward pass and substitutes a smooth derivative during differentiation. Consequently, an input gradient describes surrogate sensitivity under that computational rule. It is neither a finite-difference derivative of a hard spike train nor a causal attribution. The temporal transformation experiments provide complementary evidence about changes to actual inputs. [Shrestha and Orchard, 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/82f2b308c3b01637c607ce05f52a2fed-Abstract.html).

**Table 1. Closely related designs and the corresponding comparison in this study.**

| Mechanism | Closely related design | Change evaluated here |
|---|---|---|
| AMT | LT-Gate blends fast and slow membrane compartments | Layer activity controls the mixture of MT's two adaptation currents |
| MT-TC | Temporal self-distillation and confidence-weighted temporal alignment | A label-masked JS penalty compares neighboring windows of the same output sequence |
| SA-MT | Generalized integrate-and-fire neurons allow separate spike-induced currents | Separate spike coefficients within MT with shared voltage coupling |
| LT-DTH | DEXAT uses two spike-history traces in the threshold, and adaptive recurrent SNNs learn internal time constants | Learn the ordered decay factors of DTH's two layer-activity traces |

## 3 Proposed Adaptive Mechanisms

### 3.1 Baseline SE-adLIF model

For one layer, let \(\mathbf{x}_t\) be its input, \(\mathbf{z}_t\) its binary spikes, \(\mathbf{u}_t\) its post-reset membrane state, and \(\mathbf{w}_t\) its adaptation state. Bold quantities are neuron vectors; multiplication between state vectors is elementwise. The input current is

$$
\mathbf{I}_t=\mathbf{W}\mathbf{x}_t+\mathbf{d}+\mathbf{R}\mathbf{z}_{t-1}. \tag{1}
$$

The recurrent term is omitted where recurrence is disabled. To distinguish integration from reset, define the pre-reset membrane \(\widetilde{\mathbf{u}}_t\):

$$
\widetilde{\mathbf{u}}_t=\boldsymbol{\alpha}\odot\mathbf{u}_{t-1}+(1-\boldsymbol{\alpha})\odot(\mathbf{I}_t-\mathbf{w}_{t-1}), \tag{2}
$$

$$
\mathbf{z}_t=H(\widetilde{\mathbf{u}}_t-\boldsymbol{\theta}),\qquad
\mathbf{u}_t=(1-\mathbf{z}_t)\odot\widetilde{\mathbf{u}}_t+\mathbf{z}_t\odot\mathbf{u}_{\mathrm{rest}}, \tag{3}
$$

$$
\mathbf{w}_t=\boldsymbol{\beta}\odot\mathbf{w}_{t-1}+(1-\boldsymbol{\beta})\odot q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}\odot\mathbf{z}_t). \tag{4}
$$

Here \(H(v)=1\) for \(v>0\) and zero otherwise, including at zero. The reset uses a detached spike in differentiation, while the adaptation drive uses the current spike with its surrogate gradient. Equation (4) uses the current post-reset membrane and spike, preserving the implemented symplectic ordering. The decay factors satisfy \(\alpha_j=\exp(-\Delta/\tau_{u,j})\) and \(\beta_j=\exp(-\Delta/\tau_{w,j})\), where \(\Delta\) is the numerical integration increment. It must be distinguished from the physical duration represented by an input frame.

The weights, membrane coupling \(\mathbf{a}\), spike coupling \(\mathbf{b}\), and time-constant parameters follow the saved model configuration; \(q\) is a configured adaptation scale. Rest and threshold trainability also follow that configuration. The implemented surrogate derivative for spike argument \(v\) is

$$
g(v)=\frac{c\kappa}{2}\exp(-\kappa|v|). \tag{5}
$$

We use \(\kappa\) to distinguish the surrogate sharpness from the membrane decay \(\boldsymbol{\alpha}\). The forward spike remains binary. The output layer is a nonspiking integrator, so reported output activity refers to hidden-layer spikes rather than readout spikes.

### 3.2 Multi-timescale adaptive parent MT-SE-adLIF

MT replaces the single adaptation state by fast and slow currents \(\mathbf{w}^{f}\) and \(\mathbf{w}^{s}\). A learned neuron-specific gate is constant over a sequence:

$$
\mathbf{m}=\sigma(\boldsymbol{\ell}),\qquad
\mathbf{A}_{t-1}=\mathbf{m}\odot\mathbf{w}^{f}_{t-1}+(1-\mathbf{m})\odot\mathbf{w}^{s}_{t-1}. \tag{6}
$$

Equation (2) uses \(\mathbf{A}_{t-1}\) in place of \(\mathbf{w}_{t-1}\), followed by the same spike and reset. Both branches receive the same drive:

$$
\mathbf{w}^{k}_t=\boldsymbol{\beta}_{k}\odot\mathbf{w}^{k}_{t-1}+(1-\boldsymbol{\beta}_{k})\odot q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}\odot\mathbf{z}_t),\quad k\in\{f,s\}. \tag{7}
$$

The two branches have separate time-constant parameterizations, but share \(\mathbf{a}\), \(\mathbf{b}\), and \(q\). The phrase “constant gate” means constant across timesteps after training, not fixed before training. MT is the direct parent for AMT, MT-TC, and SA-MT.

### 3.3 Activity-dependent mixing in AMT-SE-adLIF

AMT makes the mixture depend on causal activity within the current sample. For a layer with \(N\) neurons, define its previous spike fraction

$$
\bar z_{t-1}=\frac{1}{N}\sum_{j=1}^{N}z_{t-1,j},\qquad
r^k_t=\rho_k r^k_{t-1}+(1-\rho_k)\bar z_{t-1},\quad k\in\{f,s\}. \tag{8}
$$

The activity states start at zero; the fixed decays satisfy \(0\leq\rho_f<\rho_s<1\), with configured defaults 0.9 and 0.99. The gate becomes

$$
\mathbf{m}_t=\sigma\!\left(\boldsymbol{\ell}+\mathbf{g}\,(r^f_t-r^s_t)\right),\qquad
\mathbf{A}_{t-1}=\mathbf{m}_t\odot\mathbf{w}^{f}_{t-1}+(1-\mathbf{m}_t)\odot\mathbf{w}^{s}_{t-1}. \tag{9}
$$

The layer activity is shared across neurons within a sample; \(\mathbf{g}\) and \(\boldsymbol{\ell}\) remain neuron-specific. Samples do not share activity states. The inherited membrane, reset, and adaptation-current updates are unchanged. The gain \(\mathbf{g}\) starts at zero, yielding the MT gate under matched parameters, but is not constrained to have a positive sign. AMT adds one gain per hidden neuron. Zero-gain equivalence does not imply that independently trained MT and AMT runs follow the same trajectory.

The fixed decays of 0.9 and 0.99 separate a more responsive and a more persistent activity estimate using the same two decay values as the DTH controller. Their difference provides a transient activity signal. Initializing the gain at zero lets that signal enter the mixture through training while preserving the original MT mixing rule at initialization under matched parameters. The pair of decays is a design setting evaluated here, with no established dataset-specific optimum. Figure 2 illustrates the information flow.

![AMT activity traces influence the mixture of the fast and slow adaptation currents](figures/02-amt-activity.png)

**Figure 2.** AMT filters the preceding layer spike fraction with two fixed decays. Their difference modulates the neuron-specific gate taking a weighted mixture of the two previous adaptation currents.

### 3.4 Temporal consistency regularization in MT-TC-SE-adLIF

MT-TC retains MT's state equations and inference parameter count. Let \(\mathbf{o}_{n,t}\) be the readout vector for sample \(n\). Frame probabilities and sliding-window probabilities are

$$
\mathbf{p}_{n,t}=\operatorname{softmax}(\mathbf{o}_{n,t}),\qquad
\overline{\mathbf{p}}_{n,s}=\frac{1}{K}\sum_{t=s}^{s+K-1}\mathbf{p}_{n,t}. \tag{10}
$$

Adjacent windows start one timestep apart and therefore overlap for \(K>1\). For two probability vectors,

$$
\operatorname{JS}(\mathbf{p},\mathbf{q})=\tfrac12\operatorname{KL}(\mathbf{p}\Vert\mathbf{h})+\tfrac12\operatorname{KL}(\mathbf{q}\Vert\mathbf{h}),\qquad\mathbf{h}=\tfrac12(\mathbf{p}+\mathbf{q}). \tag{11}
$$

Let \(\mathcal E\) contain adjacent window pairs whose frames have nonignored targets, whose individual windows each contain one target label, and whose two labels agree. Labels are obtained from the saved frame-to-target block map. The training objective is

$$
\mathcal L_{\mathrm{TC}}=\frac{\sum_{(n,s)\in\mathcal E}\operatorname{JS}(\overline{\mathbf{p}}_{n,s},\overline{\mathbf{p}}_{n,s+1})}{\max(1,|\mathcal E|)},\qquad
\mathcal L=\mathcal L_{\mathrm{sup}}+\lambda\mathcal L_{\mathrm{TC}}. \tag{12}
$$

Every eligible pair has equal weight across the batch. The implementation returns zero for empty eligibility and clamps probabilities before logarithms using the floating-point lower bound. The configured window is \(K=5\) and the penalty weight is \(\lambda=0.1\); the run-specific resolved settings remain authoritative.

A five-frame window averages nearby frame predictions while keeping the comparison local. At the speech preprocessing resolution it spans 20 ms, while in ECG it spans five model steps. The fixed weight of 0.1 scales the auxiliary term relative to supervised CE in every dataset. These values define the additional training objective; the saved comparisons do not supply a window-size or weight ablation. The later diagnostic windows answer a separate evaluation question.

![Two overlapping five-frame windows with same-label eligibility feed the training objective](figures/03-mt-tc-windows.png)

**Figure 3.** MT-TC training on two windows starting one step apart. Validity and label agreement determine whether their JS divergence contributes to the training loss.

The supervised loss retains dataset-specific temporal aggregation: SHD* uses summed frame softmax probabilities, SSC uses mean membrane potentials, and ECG uses summed membrane potentials within target-aligned blocks. The regularizer averages frame probabilities, not membrane potentials. All reported parent–variant loss benefits use the common supervised loss and exclude the JS penalty. The overlapping training windows also differ from the nonoverlapping 5/10/20-frame output diagnostics and input-permutation windows.

More precisely, let \(\mathcal T_{n,b}\) contain the timesteps assigned to target block \(b\) by the saved block map. The block score vector is

$$
\mathbf{s}_{n,b}=\begin{cases}
\sum_{t\in\mathcal T_{n,b}}\operatorname{softmax}(\mathbf{o}_{n,t}),&\text{SHD*},\\
|\mathcal T_{n,b}|^{-1}\sum_{t\in\mathcal T_{n,b}}\mathbf{o}_{n,t},&\text{SSC},\\
\sum_{t\in\mathcal T_{n,b}}\mathbf{o}_{n,t},&\text{ECG}.
\end{cases} \tag{12a}
$$

For the set \(\mathcal V\) of nonignored target blocks, the implemented batch classification loss is

$$
\mathcal L_{\mathrm{sup}}=\frac{1}{|\mathcal V|}\sum_{(n,b)\in\mathcal V}\left[\log\sum_c\exp(s_{n,b,c})-s_{n,b,y_{n,b}}\right]. \tag{12b}
$$

In SHD*, the sum of frame probabilities is passed as a score vector to cross-entropy; it is not replaced by the negative logarithm of a normalized temporal probability sum. The block map retains the original supervision, including ignored burn-in and padding policy. Per-record evaluation losses use the same block scores and the saved within-record reduction. This distinction is necessary because the three datasets do not share a common CE scale.

### 3.5 Independent spike feedback in SA-MT-SE-adLIF

SA-MT preserves the static learned mixture in Equation (6) and separates the branch spike coefficients:

$$
\mathbf{w}^{f}_t=\boldsymbol{\beta}_{f}\odot\mathbf{w}^{f}_{t-1}+(1-\boldsymbol{\beta}_{f})\odot q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}_{f}\odot\mathbf{z}_t), \tag{13}
$$

$$
\mathbf{w}^{s}_t=\boldsymbol{\beta}_{s}\odot\mathbf{w}^{s}_{t-1}+(1-\boldsymbol{\beta}_{s})\odot q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}_{s}\odot\mathbf{z}_t). \tag{14}
$$

The membrane coupling remains shared. The slow coefficient starts as a copy of the fast coefficient and then learns independently within the same configured bounds. Thus SA-MT adds one parameter per hidden neuron without adding recurrent state. Equality \(\mathbf{b}_{s}=\mathbf{b}_{f}\) recovers MT under otherwise matched parameters.

![MT shares the spike coefficient while SA-MT learns separate fast and slow coefficients](figures/04-sa-mt-feedback.png)

**Figure 4.** Independent spike feedback in SA-MT. Both branches retain a common voltage drive and the inherited mixing rule. The additional slow spike coefficient is initialized from the fast one.

### 3.6 Learnable activity-trace decays in LT-DTH-SE-adLIF

DTH is a separate parent built on the single-current SE-adLIF equations. It tracks the causal layer spike fraction with the recurrence in Equation (8), but initializes both traces at target activity \(r_*\). The threshold for neuron \(j\) is

$$
\theta_{t,j}=\theta_{\min}+(\theta_{\max}-\theta_{\min})\sigma\!\left(\ell^{\theta}_j+h(r^s_t-r_*)-v|r^f_t-r^s_t|\right). \tag{15}
$$

The homeostatic and transient gains \(h,v\) are learned layer scalars constrained to \([0,5]\). Threshold logits are neuron-specific. The defaults are \(r_*=0.05\), \(\theta_{\min}=0.5\), and \(\theta_{\max}=1.5\); initialization sets the threshold to 1 and both gains to zero. Equation (3) uses the dynamic threshold, while Equation (4) retains one adaptation current. The absolute trace difference in Equation (15) is the studied controller; direction-sensitive threshold extensions are outside this comparison.

LT-DTH changes the two fixed activity-trace decay factors into independently learned layer-level quantities:

$$
\rho_f=L_f+(U_f-L_f)\sigma(\eta_f),\qquad
\rho_s=L_s+(U_s-L_s)\sigma(\eta_s), \tag{16}
$$

with default ranges \([L_f,U_f]=[0.5,0.98]\) and \([L_s,U_s]=[0.985,0.9995]\). Their separation enforces the fast/slow ordering even at numerical sigmoid saturation. Given the parent decay \(\rho_k^{(0)}\), initialization uses

$$
\eta_k^{(0)}=\log\frac{\rho_k^{(0)}-L_k}{U_k-\rho_k^{(0)}}. \tag{17}
$$

All other DTH dynamics remain unchanged. The extension adds two scalar parameters per hidden layer, or four in the studied two-layer networks. A trace's e-folding duration is

$$
\tau_{\mathrm{trace},k}=-\frac{\delta_{\mathrm{frame}}}{\log\rho_k}. \tag{18}
$$

For SHD*/SSC, \(\delta_{\mathrm{frame}}=4\) ms; for ECG, duration is reported in model steps because a physical conversion has not been authenticated. These activity-trace decays are distinct from the membrane and adaptation-current time constants. They are model/layer properties shared across records, not independent per-record observations.

The LT-DTH bounds include the fixed DTH values of 0.9 and 0.99 and keep both decays inside the stable exponential-filter interval. The disjoint ranges retain the ordering while allowing each layer to learn two durations. Initializing through the inverse mapping in Equation (17) starts both filters at their DTH values. This design changes the trainability of the trace decays while leaving the homeostatic and transient terms intact. The saved experiments do not establish that the chosen bounds are optimal.

![LT-DTH uses ordered learnable decays in the inherited threshold controller](figures/05-lt-dth-threshold.png)

**Figure 5.** DTH filters the preceding layer spike fraction and combines the slow-rate deviation with the absolute fast–slow difference. LT-DTH learns the two decays while preserving the threshold controller and single adaptation current.

### 3.7 Structural comparison and evaluation quantities

**Table 2. Structural changes relative to the direct parent.** Let \(N_1,N_2\) denote hidden-layer widths. Parameter differences concern inference model parameters; auxiliary loss computation is a separate training cost.

| Mechanism | Direct parent | Changed component | Additional parameters | Additional state over parent | Hypothesis examined |
|---|---|---|---|---|---|
| AMT | MT | Activity-dependent fast/slow mixture | \(N_1+N_2\) | Two activity traces per sample/layer, broadcast across neurons | Relative benefit varies with fast/slow input variation |
| MT-TC | MT | Label-masked adjacent-window JS objective | 0 | No additional inference state | Temporal output consistency relates to useful class evidence |
| SA-MT | MT | Separate slow-branch spike coefficient | \(N_1+N_2\) | None | Distinct branch feedback is useful for transient/sustained activity |
| LT-DTH | DTH | Two learned activity-trace decays per layer | 4 | None | Threshold-control timescales relate to effective input timescales |

The additional AMT and SA-MT parameters total 720, 1,440, and 72 for the studied SHD*, SSC, and ECG networks. The implementation stores each activity trace in a neuron-shaped tensor for compatibility with the state-scanning interface; its mathematical value is shared within a layer because its initialization and drive are shared.

For input \(i\), parent \(P\), variant \(V\), and transformation \(T\), define

$$
B_i=\mathcal L_{\mathrm{sup}}(P,x_i)-\mathcal L_{\mathrm{sup}}(V,x_i),\qquad
\Delta B_i(T)=B_i(Tx_i)-B_i(x_i). \tag{19}
$$

Positive \(B_i\) indicates lower variant loss; positive \(\Delta B_i\) indicates an improved relative gap after transformation. Neither implies increased absolute accuracy. Accuracy differences use variant minus parent in percentage points. Each dataset uses its own temporal aggregation for CE.

## 4 Experimental Setup

### 4.1 Datasets and evaluation splits

Spiking Heidelberg Digits (SHD) comprises audio-derived spike trains for 20 spoken-digit classes in English and German. The dataset provides 8,156 official training recordings and 2,264 official test recordings. Baronig et al. distinguish a test-selected SHD protocol from SHD*, which selects the epoch using a held-out portion of the training set. We use SHD* throughout for the latter evaluation protocol on the same recordings. A fixed 20% holdout with split seed 42 yields 6,525 training and 1,631 validation recordings. The official test partition is separate from checkpoint selection. [Cramer et al., 2022](https://arxiv.org/abs/1910.07407), [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z).

Spiking Speech Commands (SSC) comprises 35 classes and uses the official 75,466/9,981/20,382 training, validation, and test recording partitions. For both speech datasets, the preprocessing reduces 700 cochlear channels to 140 and pools events into 4-ms frames. The stored minimum sequence lengths are 250 frames for SHD* and 300 for SSC. The first 10 frames are excluded from scored outputs. The ordinary scores follow the saved loss masks, including stored minimum-length padding where scored. The input descriptors and window diagnostics use their separately defined valid supports. [Heidelberg dataset release](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

The ECG task uses the event-encoded QT Database benchmark of Yin et al., also used by Baronig et al. Each stored sequence has 1,301 model steps with four signed event channels. The task predicts one of six labels per step. The supplied training partition contains 618 sequences, of which 588 are used for training and 30 for validation using a fixed seed-42 split. The archived test evaluation covers 141 sequences. The saved target conversion uses the argmax of each label vector, assigning all-zero vectors to class 0, and applies no burn-in. Model steps are the reporting unit for this derived dataset. Patient identities are unavailable for the stored sequences, so the sequence split does not establish a patient-disjoint evaluation. [Laguna et al., 1997](https://physionet.org/content/qtdb/1.0.0/eval/), [Yin et al., 2021](https://www.nature.com/articles/s42256-021-00397-w), [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z).

**Table 3. Dataset-specific settings for the matched comparisons.**

| Setting | SHD* | SSC | ECG |
|---|---|---|---|
| Scored unit and classes | Recording, 20 | Recording, 35 | Labeled step, 6 |
| Train / validation / archived test sequences | 6,525 / 1,631 / 2,264 | 75,466 / 9,981 / 20,382 | 588 / 30 / 141 |
| Channels / hidden widths / outputs | 140 / 360, 360 / 20 | 140 / 720, 720 / 35 | 4 / 36, 36 / 6 |
| Input time unit / stored minimum / burn-in | 4 ms / 250 / 10 | 4 ms / 300 / 10 | Model step / 1,301 stored / 0 |
| Batch / epoch budget / initial learning rate | 256 / 300 / 0.01 | 256 / 40 / 0.006 | 64 / 400 / 0.01 |
| Adaptation coupling scale / integrator time constant | 0.4 / 15 | 0.4 / 15 | 0.2 / 3 |
| Supervised score before CE | Sum of frame softmax vectors | Mean membrane scores | Sum of membrane scores per target block |

### 4.2 Architecture, training and numerical conditions

All six study models use two sequential recurrent spiking hidden layers and a nonspiking leaky-integrator readout. Within a dataset, the layers have the same widths, input preprocessing, optimizer, epoch budget, and checkpoint rule. Both hidden layers use the mechanism assigned to the model. The inherited membrane and adaptation time-constant ranges are 5–25 and 60–300 in model units. MT and its variants add a slow branch with a range of 300–600. The implementation uses a unit integration step, surrogate sharpness 5, and adaptation scale 120. Dropout is 0.15. Training uses Adam (betas 0.9 and 0.999, epsilon 10⁻⁸), gradient clipping at 1.5, plateau scheduling with a factor of 0.9 and patience of 9,999, and no early stopping. The checkpoint with the highest validation accuracy is selected. MT-TC alone includes the additional JS term in training.

The matching training seeds are 42, 123, and 456. The fixed SHD* and ECG splits are independent of the model-initialization seed. Shared parents are counted once per dataset and seed, giving 54 distinct dataset–model–seed checkpoints. Ordinary evaluation and saved timing use float32 high matrix multiplication precision. The saved cost environments record an NVIDIA RTX 4090, Python 3.11, PyTorch 2.6.0 with CUDA 12.4, and dataset-specific batch sizes. The input-gradient diagnostics use a separate fixed highest matrix multiplication mode with corresponding forward anchors. They retain the ordinary source-mode results as a separate reference.

### 4.3 Outcomes, uncertainty and temporal probes

Accuracy is the share of correctly classified recordings for speech and scored steps for ECG. CE is computed from the supervised scores in Equation (12a) using the saved target and padding conventions. Within each dataset and seed, we compute the accuracy gap as variant minus parent in percentage points (pp) and the loss benefit as parent CE minus variant CE, so positive gaps favor the variant. CE is compared within datasets because the score aggregation differs across datasets. Tables report means and sample SDs over the three matched training seeds unless a per-seed triplet is specified. Accuracies from the archived test evaluation are descriptive because the test results had been seen during development. All ordinary scores use inference without test-time augmentation.

We assess temporal sensitivity on fixed validation cohorts. In paired interventions, the two models receive the same transformed recordings. Temporal scaling uses factors of 0.9 and 1.1. Window permutation reorders 5-, 10-, or 20-frame speech windows while preserving channel event counts. Random deletion removes 10% of events under the saved budget rule and uses three shared realizations, averaged within recording and seed. Scaling and deletion intervals come from the original speaker-clustered percentile bootstrap, with a Bonferroni adjustment for three effects per SHD* pair and twelve effects across SSC pairs. Nominal coverage for each interval is 98.33% for SHD* and 99.58% for SSC, targeting 95% within each separate family. The intervals are exploratory and conditional on the trained checkpoints and observed speakers. ECG is described across records and seeds without population intervals. In the separate gradient and constrained-input diagnostics, weights are frozen and the objective is supervised CE.

## 5 Comparative Performance Analysis

### 5.1 Classification accuracy

The direct comparisons are AMT versus MT, MT-TC versus MT, SA-MT versus MT, and LT-DTH versus DTH. Table 4 shows the clean validation results and historical test accuracies side by side. Figure 6 displays the individual validation gaps. Shared MT values reappear where they define a separate comparison. Bold marks the higher absolute accuracy within each row and split at the displayed precision.

**Table 4. Clean validation and historical test accuracy (%, mean ± sample SD).**

| Dataset | Variant / parent | Parent val. | Variant val. | Val. gap (pp) | Parent hist. test | Variant hist. test |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | **99.264 ± 0.061** | 99.019 ± 0.106 | −0.245 ± 0.123 | **94.611 ± 0.234** | 92.712 ± 1.940 |
| SHD* | MT-TC / MT | **99.264 ± 0.061** | 99.183 ± 0.094 | −0.082 ± 0.094 | **94.611 ± 0.234** | 93.802 ± 0.950 |
| SHD* | SA-MT / MT | **99.264 ± 0.061** | 99.142 ± 0.245 | −0.123 ± 0.221 | **94.611 ± 0.234** | 93.728 ± 0.521 |
| SHD* | LT-DTH / DTH | 99.080 ± 0.061 | **99.142 ± 0.319** | +0.061 ± 0.373 | **94.494 ± 0.518** | 93.978 ± 0.627 |
| SSC | AMT / MT | **82.153 ± 0.272** | 82.046 ± 0.174 | −0.107 ± 0.389 | 80.071 ± 0.137 | **80.255 ± 0.185** |
| SSC | MT-TC / MT | **82.153 ± 0.272** | 82.113 ± 0.180 | −0.040 ± 0.451 | 80.071 ± 0.137 | **80.143 ± 0.110** |
| SSC | SA-MT / MT | **82.153 ± 0.272** | 81.882 ± 0.065 | −0.271 ± 0.277 | 80.071 ± 0.137 | **80.097 ± 0.245** |
| SSC | LT-DTH / DTH | 81.578 ± 0.347 | **81.592 ± 0.050** | +0.013 ± 0.336 | 79.955 ± 0.462 | **80.170 ± 0.195** |
| ECG | AMT / MT | 86.240 ± 0.071 | **86.566 ± 0.175** | +0.325 ± 0.215 | 87.810 ± 0.485 | **87.830 ± 0.181** |
| ECG | MT-TC / MT | **86.240 ± 0.071** | 86.100 ± 0.361 | −0.140 ± 0.291 | 87.810 ± 0.485 | **88.130 ± 0.438** |
| ECG | SA-MT / MT | 86.240 ± 0.071 | **86.422 ± 0.444** | +0.181 ± 0.406 | 87.810 ± 0.485 | **88.392 ± 0.219** |
| ECG | LT-DTH / DTH | 86.028 ± 0.229 | **86.466 ± 0.309** | +0.438 ± 0.216 | 87.630 ± 0.313 | **87.673 ± 0.613** |

![Paired validation accuracy gaps by dataset, pair, and training seed](figures/06-validation-accuracy.png)

**Figure 6.** Clean validation accuracy gaps in percentage points. Points show the three matching training seeds. Zero marks equal accuracy. Each variant is compared with its direct parent.

On SHD*, MT has the highest observed clean validation mean among the six models. MT-TC has the highest validation mean among the four variants, while LT-DTH is the only variant with a positive mean gap against its own parent. The LT-DTH gap varies by seed. The historical test means favor the parent in all four pairings, including DTH over LT-DTH. The change across splits limits what can be inferred from the small clean validation gaps.

On SSC, MT again has the highest clean validation mean and MT-TC leads the four variants on that split. LT-DTH is close to DTH, and the magnitude of the mean difference is smaller than the variation across matching seeds. AMT has the highest historical test mean among the six, with the direction of its gap to MT changing across seeds. On ECG, AMT has the highest clean validation mean and LT-DTH has the largest positive paired mean gap. The relative gap depends on the parent. SA-MT has the highest historical ECG test mean, with a higher score than MT at each of the three saved seeds.

### 5.2 Supervised cross-entropy

Table 5 reports absolute supervised CE and its paired benefit. On SSC, MT-TC has a small negative mean accuracy gap and a positive mean CE benefit. The two metrics can diverge because CE uses the full vector of predicted scores while accuracy uses only the selected class. LT-DTH has positive mean clean CE benefit in all three datasets, but the paired SD exceeds the benefit in each. AMT and SA-MT have positive mean CE benefits on ECG and negative ones on both speech datasets.

**Table 5. Clean validation CE and paired benefit. Bold marks lower absolute mean CE within the pair.**

| Dataset | Variant / parent | Parent CE | Variant CE | Paired benefit | Benefit (42 / 123 / 456) |
| --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | **0.06651 ± 0.02406** | 0.07386 ± 0.02263 | −0.00734 ± 0.03660 | +0.0215 / +0.0050 / −0.0485 |
| SHD* | MT-TC / MT | **0.06651 ± 0.02406** | 0.06859 ± 0.01114 | −0.00208 ± 0.01295 | +0.0128 / −0.0079 / −0.0111 |
| SHD* | SA-MT / MT | **0.06651 ± 0.02406** | 0.07081 ± 0.02463 | −0.00430 ± 0.00734 | −0.0022 / −0.0125 / +0.0018 |
| SHD* | LT-DTH / DTH | 0.06554 ± 0.01552 | **0.05724 ± 0.00160** | +0.00830 ± 0.01570 | −0.0059 / +0.0057 / +0.0251 |
| SSC | AMT / MT | **0.62163 ± 0.01627** | 0.62539 ± 0.02095 | −0.00375 ± 0.02702 | −0.0346 / +0.0157 / +0.0076 |
| SSC | MT-TC / MT | 0.62163 ± 0.01627 | **0.61543 ± 0.01767** | +0.00620 ± 0.02820 | +0.0089 / +0.0329 / −0.0233 |
| SSC | SA-MT / MT | **0.62163 ± 0.01627** | 0.62747 ± 0.01245 | −0.00584 ± 0.01657 | −0.0012 / +0.0079 / −0.0242 |
| SSC | LT-DTH / DTH | 0.64109 ± 0.02391 | **0.62592 ± 0.01909** | +0.01518 ± 0.03041 | +0.0203 / +0.0427 / −0.0175 |
| ECG | AMT / MT | 0.37311 ± 0.00363 | **0.36689 ± 0.00647** | +0.00622 ± 0.00867 | −0.0016 / +0.0047 / +0.0156 |
| ECG | MT-TC / MT | **0.37311 ± 0.00363** | 0.38236 ± 0.01366 | −0.00925 ± 0.01121 | −0.0185 / +0.0032 / −0.0125 |
| ECG | SA-MT / MT | 0.37311 ± 0.00363 | **0.37079 ± 0.01792** | +0.00232 ± 0.01452 | −0.0017 / +0.0184 / −0.0097 |
| ECG | LT-DTH / DTH | 0.38115 ± 0.00277 | **0.36771 ± 0.01609** | +0.01344 ± 0.01581 | +0.0248 / +0.0201 / −0.0046 |

## 6 Spike Activity and Computational Cost Analysis

### 6.1 Hidden layer activity

We count hidden spikes per stored test sequence and report each hidden layer's firing fraction across neuron–frame opportunities. This scope includes burn-in and the saved minimum padding and excludes extra padding introduced to align batch lengths. The output integrators do not emit spikes. Table 6 separates per-layer rates from total spike counts. Figure 7 compares the changes in total hidden spikes with changes in recorded forward time. The activity comparison uses the same three seed pairs as the accuracy comparison.

### 6.2 Parameter counts, operation accounting and timing

AMT and SA-MT each add one learned coefficient per hidden neuron. LT-DTH adds two learned scalars per hidden layer. MT-TC adds no inference parameters. Table 6 lists trainable parameter counts and historical forward time alongside estimated SynOps and arithmetic GFLOPs. SynOps estimate event-driven accumulation with dense fan-out. Arithmetic GFLOPs use the saved padded batch shapes and count two FLOPs per multiply–accumulate while excluding nonlinear and comparison operations. The ECG cost evaluator counts its first input projection separately as dense MACs and excludes it from historical SynOps, even though the saved ECG values are signed events.

**Table 6. Hidden activity and computation per stored test sequence.**

| Dataset · model | L1 / L2 firing (%) | Total hidden spikes | Total / trainable parameters | SynOps (millions) | Arithmetic GFLOPs | Forward (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* · MT | 9.33 ± 0.62 / 2.48 ± 0.10 | 10637 ± 609 | 452,200 / 451,460 | 9.86 ± 0.42 | 0.2490 ± 0.0000 | 1.668 ± 0.026 |
| SHD* · AMT | 9.61 ± 0.11 / 2.32 ± 0.50 | 10740 ± 376 | 452,920 / 452,180 | 9.98 ± 0.12 | 0.2508 ± 0.0000 | 1.845 ± 0.121 |
| SHD* · MT-TC | 9.43 ± 0.52 / 2.38 ± 0.33 | 10628 ± 514 | 452,200 / 451,460 | 9.88 ± 0.34 | 0.2490 ± 0.0000 | 1.544 ± 0.077 |
| SHD* · SA-MT | 9.30 ± 0.47 / 2.60 ± 0.20 | 10712 ± 588 | 452,920 / 452,180 | 9.87 ± 0.37 | 0.2498 ± 0.0000 | 1.588 ± 0.005 |
| SHD* · DTH | 9.24 ± 0.26 / 2.44 ± 0.48 | 10514 ± 613 | 451,484 / 450,744 | 9.78 ± 0.30 | 0.2504 ± 0.0000 | 1.610 ± 0.040 |
| SHD* · LT-DTH | 9.38 ± 0.64 / 1.97 ± 0.08 | 10220 ± 503 | 451,488 / 450,748 | 9.71 ± 0.39 | 0.2504 ± 0.0000 | 1.788 ± 0.005 |
| SSC · MT | 10.11 ± 0.12 / 12.80 ± 0.37 | 49500 ± 581 | 1,692,790 / 1,691,315 | 58.35 ± 0.32 | 1.0222 ± 0.0000 | 1.699 ± 0.143 |
| SSC · AMT | 10.13 ± 0.77 / 12.73 ± 0.40 | 49383 ± 2491 | 1,694,230 / 1,692,755 | 58.29 ± 3.00 | 1.0261 ± 0.0000 | 2.020 ± 0.112 |
| SSC · MT-TC | 9.94 ± 0.68 / 12.45 ± 0.47 | 48359 ± 2137 | 1,692,790 / 1,691,315 | 57.23 ± 2.56 | 1.0222 ± 0.0000 | 1.834 ± 0.110 |
| SSC · SA-MT | 10.17 ± 0.73 / 12.58 ± 0.16 | 49151 ± 1644 | 1,694,230 / 1,692,755 | 58.17 ± 2.31 | 1.0239 ± 0.0000 | 1.759 ± 0.016 |
| SSC · DTH | 8.82 ± 1.14 / 12.29 ± 0.72 | 45602 ± 4031 | 1,691,354 / 1,689,879 | 53.51 ± 4.73 | 1.0252 ± 0.0000 | 1.744 ± 0.161 |
| SSC · LT-DTH | 8.85 ± 0.35 / 11.51 ± 0.43 | 43981 ± 1696 | 1,691,358 / 1,689,883 | 52.34 ± 1.80 | 1.0252 ± 0.0000 | 1.913 ± 0.014 |
| ECG · MT | 21.23 ± 2.62 / 35.70 ± 2.49 | 26665 ± 378 | 4,836 / 4,758 | 1.42 ± 0.04 | 0.0140 ± 0.0000 | 44.670 ± 0.529 |
| ECG · AMT | 22.75 ± 1.12 / 36.04 ± 0.78 | 27536 ± 387 | 4,908 / 4,830 | 1.48 ± 0.03 | 0.0149 ± 0.0000 | 45.960 ± 1.061 |
| ECG · MT-TC | 24.69 ± 1.50 / 35.69 ± 1.32 | 28281 ± 989 | 4,836 / 4,758 | 1.53 ± 0.06 | 0.0140 ± 0.0000 | 46.337 ± 0.493 |
| ECG · SA-MT | 22.31 ± 1.22 / 35.69 ± 2.18 | 27167 ± 950 | 4,908 / 4,830 | 1.45 ± 0.05 | 0.0144 ± 0.0000 | 42.426 ± 1.115 |
| ECG · DTH | 24.83 ± 3.99 / 39.34 ± 2.86 | 30058 ± 2822 | 4,768 / 4,690 | 1.61 ± 0.17 | 0.0147 ± 0.0000 | 43.915 ± 0.310 |
| ECG · LT-DTH | 25.39 ± 5.07 / 38.21 ± 1.97 | 29789 ± 1456 | 4,772 / 4,694 | 1.61 ± 0.13 | 0.0147 ± 0.0000 | 45.911 ± 1.139 |

![Paired changes in total hidden spikes and recorded forward time](figures/07-activity-cost.png)

**Figure 7.** Variant-minus-parent contrasts from the saved test cost records. Left and right panels use their own scales and units. Bars show means and error bars show sample SD across seeds.

Forward time covers the synchronized network forward pass with two warm-up batches and three timing repeats. It excludes data loading, transfer, loss, and prediction aggregation. Evaluator versions and session details varied. For example, on SHD*, LT-DTH has fewer hidden spikes than DTH on average while its recorded forward time is longer. No energy was measured, and the timing differences are descriptive across sessions.

## 7 Temporal Characteristics and Sensitivity Analysis

### 7.1 Temporal scaling

Here we report the change in CE benefit relative to the clean comparison. A positive change means that the variant's loss changed more favorably than its parent's. This contrast can increase when both models perform worse in absolute terms. Rescaling changes duration, event rate, and ordering at the bin scale together. For ECG, a nearest-bin-center mapping transforms events, targets and masks jointly, with target-aligned blocks rebuilt afterward. Event counts and label proportions can change.

**Table 7. Change in CE benefit after temporal scaling, with saved intervals in brackets for speech.**

| Dataset | Variant / parent | Scale 0.9 | Scale 1.1 |
| --- | --- | --- | --- |
| SHD* | AMT / MT | −0.00873 ± 0.01145 [−0.03209, +0.00722] | +0.00211 ± 0.02837 [−0.02188, +0.02603] |
| SHD* | MT-TC / MT | −0.02303 ± 0.02323 [−0.04618, −0.00211] | +0.00906 ± 0.00945 [−0.00755, +0.02855] |
| SHD* | SA-MT / MT | −0.01193 ± 0.01218 [−0.03652, +0.00468] | +0.00050 ± 0.01483 [−0.02183, +0.01863] |
| SHD* | LT-DTH / DTH | −0.01136 ± 0.01847 [−0.03714, +0.01577] | −0.00212 ± 0.01788 [−0.01587, +0.01296] |
| SSC | AMT / MT | +0.00736 ± 0.01116 [−0.00249, +0.01673] | −0.00587 ± 0.02122 [−0.01733, +0.00577] |
| SSC | MT-TC / MT | +0.00580 ± 0.01803 [−0.00667, +0.01780] | −0.00681 ± 0.00776 [−0.01684, +0.00479] |
| SSC | SA-MT / MT | −0.00235 ± 0.01379 [−0.01350, +0.00916] | −0.00904 ± 0.00513 [−0.02083, +0.00216] |
| SSC | LT-DTH / DTH | −0.00882 ± 0.02059 [−0.02386, +0.00582] | +0.01409 ± 0.01651 [+0.00246, +0.02577] |
| ECG | AMT / MT | +0.00662 ± 0.02131 | +0.00236 ± 0.01206 |
| ECG | MT-TC / MT | +0.00944 ± 0.01385 | −0.00315 ± 0.01678 |
| ECG | SA-MT / MT | −0.00164 ± 0.02842 | −0.00642 ± 0.01625 |
| ECG | LT-DTH / DTH | −0.00366 ± 0.03230 | +0.00432 ± 0.02108 |

On SHD*, temporal compression at 0.9 reduces the relative CE benefit of MT-TC in all three seeds. Its saved interval is below zero. On SSC, expanding time at 1.1 gives a positive fixed-cohort interval for LT-DTH. Other scaling intervals include zero. The ECG results are descriptive, with substantial seed variation and limited sequence coverage.

### 7.2 Window permutation

The speech experiment reorders complete, nonoverlapping windows after the first ten physical burn-in frames, with one order shared across channels. The three widths correspond to 20, 40 and 80 ms. The remainder at the end of each recording and synthetic padding are kept fixed. Within-window order and per-channel event totals are preserved. Three realizations per width are averaged before the training-seed summaries, retaining ineffective and ineligible recordings in the evaluation cohort. Table 8 gives the absolute permuted results for the parent and variant and the change in relative CE benefit. ECG is outside this experiment because moving windows across time-varying labels requires an explicit target-preserving transformation contract.

**Table 8. Absolute performance after speech window permutation and change in CE benefit.**

| Dataset · variant / parent | Frames | Parent acc. (%) | Variant acc. (%) | Parent CE | Variant CE | Change in benefit |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* · AMT / MT | 5 | 9.50 ± 0.62 | **9.56 ± 0.43** | 23.189 ± 1.480 | **21.116 ± 1.991** | +2.081 ± 0.993 |
| SHD* · AMT / MT | 10 | 12.83 ± 0.67 | **12.86 ± 1.45** | 21.129 ± 0.587 | **20.353 ± 1.302** | +0.783 ± 1.471 |
| SHD* · AMT / MT | 20 | **21.49 ± 0.06** | 20.47 ± 1.85 | **14.473 ± 0.641** | 14.937 ± 2.446 | −0.457 ± 2.042 |
| SHD* · MT-TC / MT | 5 | 9.50 ± 0.62 | **10.10 ± 0.64** | **23.189 ± 1.480** | 23.630 ± 5.389 | −0.438 ± 5.235 |
| SHD* · MT-TC / MT | 10 | 12.83 ± 0.67 | **13.28 ± 1.42** | **21.129 ± 0.587** | 21.713 ± 3.116 | −0.582 ± 2.845 |
| SHD* · MT-TC / MT | 20 | 21.49 ± 0.06 | **21.78 ± 0.71** | **14.473 ± 0.641** | 15.056 ± 1.534 | −0.581 ± 1.638 |
| SHD* · SA-MT / MT | 5 | **9.50 ± 0.62** | 9.42 ± 1.45 | **23.189 ± 1.480** | 25.211 ± 6.148 | −2.017 ± 4.932 |
| SHD* · SA-MT / MT | 10 | 12.83 ± 0.67 | **13.30 ± 1.16** | 21.129 ± 0.587 | **21.123 ± 2.094** | +0.011 ± 2.089 |
| SHD* · SA-MT / MT | 20 | 21.49 ± 0.06 | **22.09 ± 1.30** | 14.473 ± 0.641 | **14.118 ± 0.437** | +0.359 ± 0.939 |
| SHD* · LT-DTH / DTH | 5 | 8.20 ± 0.75 | **8.86 ± 0.78** | 27.606 ± 3.823 | **24.342 ± 0.519** | +3.256 ± 4.002 |
| SHD* · LT-DTH / DTH | 10 | 11.79 ± 0.71 | **13.11 ± 1.27** | 22.675 ± 1.910 | **20.712 ± 0.740** | +1.955 ± 1.247 |
| SHD* · LT-DTH / DTH | 20 | 21.34 ± 0.62 | **21.86 ± 0.98** | 14.848 ± 0.972 | **14.130 ± 0.511** | +0.709 ± 0.504 |
| SSC · AMT / MT | 5 | **9.95 ± 0.70** | 9.49 ± 0.17 | **4.907 ± 0.431** | 5.034 ± 0.724 | −0.123 ± 0.308 |
| SSC · AMT / MT | 10 | **12.12 ± 0.77** | 12.09 ± 0.55 | **4.970 ± 0.400** | 4.984 ± 0.710 | −0.011 ± 0.301 |
| SSC · AMT / MT | 20 | 18.55 ± 1.10 | **18.74 ± 0.93** | 4.433 ± 0.230 | **4.427 ± 0.537** | +0.010 ± 0.292 |
| SSC · MT-TC / MT | 5 | **9.95 ± 0.70** | 9.52 ± 0.26 | 4.907 ± 0.431 | **4.900 ± 0.359** | +0.001 ± 0.629 |
| SSC · MT-TC / MT | 10 | 12.12 ± 0.77 | **12.19 ± 0.50** | 4.970 ± 0.400 | **4.890 ± 0.332** | +0.074 ± 0.578 |
| SSC · MT-TC / MT | 20 | **18.55 ± 1.10** | 18.43 ± 1.14 | **4.433 ± 0.230** | 4.450 ± 0.260 | −0.023 ± 0.343 |
| SSC · SA-MT / MT | 5 | **9.95 ± 0.70** | 8.68 ± 0.57 | **4.907 ± 0.431** | 5.048 ± 0.423 | −0.135 ± 0.732 |
| SSC · SA-MT / MT | 10 | **12.12 ± 0.77** | 11.00 ± 0.49 | **4.970 ± 0.400** | 5.129 ± 0.341 | −0.153 ± 0.639 |
| SSC · SA-MT / MT | 20 | **18.55 ± 1.10** | 17.29 ± 0.51 | **4.433 ± 0.230** | 4.691 ± 0.173 | −0.252 ± 0.329 |
| SSC · LT-DTH / DTH | 5 | **8.70 ± 1.11** | 8.33 ± 0.31 | 5.201 ± 0.566 | **4.978 ± 0.271** | +0.207 ± 0.650 |
| SSC · LT-DTH / DTH | 10 | **11.20 ± 1.08** | 10.59 ± 0.17 | 5.268 ± 0.552 | **5.149 ± 0.478** | +0.104 ± 0.656 |
| SSC · LT-DTH / DTH | 20 | **17.53 ± 1.60** | 17.08 ± 0.97 | 4.793 ± 0.551 | **4.757 ± 0.578** | +0.021 ± 0.566 |

Permutation causes large absolute accuracy losses for variants and parents on both datasets even when the variant's relative loss benefit improves. Width affects how much order is preserved within each window. Figure 8 shows the absolute accuracy curves together with diagnostic-input contrasts.

### 7.3 Random event deletion

Deletion preserves sequence lengths and targets and removes events from the same input for both models. It changes event density as well as local temporal statistics, so the change in CE benefit cannot isolate a single temporal feature.

**Table 9. Change in CE benefit after random 10% event deletion, with saved intervals in brackets for speech.**

| Dataset | Variant / parent | Change in CE benefit |
| --- | --- | --- |
| SHD* | AMT / MT | +0.00148 ± 0.02225 [−0.00691, +0.01140] |
| SHD* | MT-TC / MT | +0.00822 ± 0.00854 [−0.00351, +0.02101] |
| SHD* | SA-MT / MT | +0.00234 ± 0.00647 [−0.00927, +0.01106] |
| SHD* | LT-DTH / DTH | −0.00578 ± 0.00750 [−0.01332, −0.00044] |
| SSC | AMT / MT | +0.00465 ± 0.00823 [−0.00339, +0.01226] |
| SSC | MT-TC / MT | −0.00138 ± 0.01169 [−0.00912, +0.00574] |
| SSC | SA-MT / MT | −0.00351 ± 0.01100 [−0.01181, +0.00479] |
| SSC | LT-DTH / DTH | −0.00236 ± 0.00884 [−0.01106, +0.00578] |
| ECG | AMT / MT | −0.00559 ± 0.01435 |
| ECG | MT-TC / MT | −0.00090 ± 0.02023 |
| ECG | SA-MT / MT | +0.00725 ± 0.00702 |
| ECG | LT-DTH / DTH | +0.00636 ± 0.01933 |

The SHD* LT-DTH contrast is negative and its saved interval excludes zero. The other SHD* intervals and all SSC deletion intervals include zero. On ECG, the LT-DTH and SA-MT mean contrasts are modestly positive, but the analysis is descriptive and has no patient-level inference.

### 7.4 Natural input features, gradients and constrained diagnostic inputs

The input characterization uses mean activity, fast/slow variability contrast, and an autocorrelation decay descriptor. Analysis windows span 20 and 200 ms for speech and 20 and 200 model steps for ECG. Synthetic padding is excluded from descriptor support. The saved adjusted analyses of the speech data control for class, speaker, duration and activity; their intervals are conditional on the saved cohorts. The SHD* autocorrelation association for AMT is positive in the saved cohort interval with mixed seed signs, and the fast/slow contrast interval includes zero. The SA-MT case also has a positive SHD* autocorrelation interval with mixed signs. LT-DTH's SHD* adjusted autocorrelation interval includes zero. The ECG analysis lacks patient identifiers and its associations are descriptive.

Input surrogate-gradient profiles cover 40 SHD*, 70 SSC and 30 ECG validation sequences per checkpoint under the fixed numerical mode. They characterize sensitivity under the saved surrogate and sample selection. Separate diagnostic optimization uses four fixed records per checkpoint and six steps, relocating up to 1% of the original events within channels and preserving sequence length, labels, masks and per-channel totals. ECG polarity totals are preserved separately. Three matched random inputs use the actual movement budget and channel allocation. Both models receive each input. A diagnostic input can be selected using the parent or using the variant.

**Table 10. Optimized-minus-random change in CE benefit for both selection origins.**

| Dataset | Variant / parent | Parent selected | Variant selected |
| --- | --- | --- | --- |
| SHD* | AMT / MT | +1.7725 ± 0.8773 | −2.5054 ± 3.1850 |
| SHD* | MT-TC / MT | +1.8089 ± 2.9030 | −1.7101 ± 1.8983 |
| SHD* | SA-MT / MT | +0.8799 ± 1.0373 | −2.5381 ± 1.9884 |
| SHD* | LT-DTH / DTH | +2.0591 ± 1.1939 | −2.2439 ± 1.4061 |
| SSC | AMT / MT | +0.1997 ± 0.8725 | −0.8353 ± 0.9687 |
| SSC | MT-TC / MT | +1.0201 ± 0.5957 | −1.1393 ± 0.8123 |
| SSC | SA-MT / MT | +0.9709 ± 0.6828 | −1.2004 ± 0.3587 |
| SSC | LT-DTH / DTH | +1.5638 ± 0.8677 | −0.7668 ± 0.9528 |
| ECG | AMT / MT | −0.0007 ± 0.0095 | −0.0608 ± 0.0456 |
| ECG | MT-TC / MT | +0.0397 ± 0.0078 | −0.0484 ± 0.0122 |
| ECG | SA-MT / MT | +0.0143 ± 0.0124 | −0.0242 ± 0.0285 |
| ECG | LT-DTH / DTH | +0.0217 ± 0.0455 | −0.0448 ± 0.0167 |

![Absolute accuracy under window permutation and effects of both optimization origins](figures/08-temporal-sensitivity.png)

**Figure 8.** Speech panels show mean absolute permuted accuracy at the three registered widths. Dashed lines show parents and solid lines show variants. The lower panel shows optimized-minus-random CE contrasts for each selection origin. The error bars in that panel show seed SD. The optimization contrast has a separate cohort and outcome from speech permutation.

We retain all 216 diagnostic optimization attempts, of which 171 produced an accepted nonzero change. A positive optimized-minus-random contrast means the parent–variant CE gap moves in the variant's favor relative to matched random controls. The mean is positive in 11 of 12 dataset–pair cells when the parent selects the inputs. When the variant selects them, all 12 are negative. This reversal indicates strong dependence on the model used to select the diagnostic input. Fixed labels and event totals do not guarantee that the altered recording retains its original perceptual content.

## 8 Discussion

Each mechanism modifies a different part of a common adaptive model. AMT changes the mixture according to recent activity, with no consistent benefit across the two speech tasks and ECG. SA-MT permits independent spike-dependent feedback and shows the strongest historical ECG test result of the six models, alongside a weaker mean accuracy on both speech validation sets. LT-DTH has positive mean clean accuracy and CE gaps in all three datasets, with different within-seed behavior and historical results. Its learned time constants vary by layer in SHD*, which shows that the filter departs from its initial assignment. This does not establish that it matches a particular input timescale or mediates the observed benefits.

MT-TC provides an objective-only comparison. Its SSC mean CE benefit coexists with a small negative accuracy gap. In the separate SSC window diagnostics, smoother output distributions and lower window CE occur at all three tested widths for seeds 42 and 123, with the opposite trend for seed 456. The SHD* adjacent-window JS comparison favors MT-TC only for seed 42. A consistency term can encourage agreement across nearby windows even when the evidence for the correct class changes. Its value should be judged jointly with CE and accuracy under the intended scoring rule.

The absolute degradation under permutation shows that parents and variants depend on preserved temporal structure in the speech benchmarks. Changes in paired CE gaps show which trained model was relatively less affected under a specific transformation. Signs and magnitudes differ across transformations. The diagnostic inputs further show that conclusions about sensitivity depend on the input-selection model. These findings bound the mechanistic claims that can be drawn from correlations in natural recordings and from surrogate gradients.

The three matched seeds support a descriptive comparison of the saved models. The validation sets also informed checkpoint selection, and historical test results were already visible during development. Fresh confirmation remains open. The ECG split lacks verified patient identities and the derived time axis has no established mapping to physical milliseconds. The parameter choices define the mechanisms evaluated here. Systematic comparisons of those choices, independently selected held-out tests, patient-disjoint evaluation where identifiers are available, and controlled hardware measurements would address different open questions.

## 9 Conclusion

We compared activity-dependent mixing, temporal consistency training, separate spike feedback, and learnable activity-trace decays against their respective MT or DTH parents. The variants showed small, dataset-dependent changes in accuracy and supervised CE, with different behavior across seeds and splits. Reordering windows impaired absolute speech recognition for both the parents and the variants. Diagnostic input contrasts depended on which model selected the input, and hidden spike counts and recorded forward times could move in opposite directions. The results characterize four distinct extensions of SE-adLIF and identify the conditions under which their measured effects merit independent confirmation.

## References

1. Baronig, M., Ferrand, R., Sabathiel, S., and Legenstein, R. (2025). [Advancing spatio-temporal processing through adaptation in spiking neural networks](https://www.nature.com/articles/s41467-025-60878-z). *Nature Communications*, 16, 5776. DOI: 10.1038/s41467-025-60878-z.
2. Bellec, G., Salaj, D., Subramoney, A., Legenstein, R., and Maass, W. (2018). [Long short-term memory and learning-to-learn in networks of spiking neurons](https://papers.neurips.cc/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html). *Advances in Neural Information Processing Systems*, 31.
3. Bittar, A., and Garner, P. N. (2022). [A surrogate gradient spiking baseline for speech command recognition](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full). *Frontiers in Neuroscience*, 16, 865897. DOI: 10.3389/fnins.2022.865897.
4. Fang, W., Yu, Z., Chen, Y., Masquelier, T., Huang, T., and Tian, Y. (2021). [Incorporating Learnable Membrane Time Constant To Enhance Learning of Spiking Neural Networks](https://openaccess.thecvf.com/content/ICCV2021/html/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.html). *ICCV*, 2661–2671.
5. Perez-Nieves, N., Leung, V. C. H., Dragotti, P. L., and Goodman, D. F. M. (2021). [Neural heterogeneity promotes robust learning](https://www.nature.com/articles/s41467-021-26022-3). *Nature Communications*, 12, 5791. DOI: 10.1038/s41467-021-26022-3.
6. Deng, S., Li, Y., Zhang, S., and Gu, S. (2022). [Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting](https://openreview.net/pdf?id=_XNtisL32jv). *ICLR*.
7. Yan, J., Wang, C., Ma, D., Tang, H., Zheng, Q., and Pan, G. (2025). [Training High Performance Spiking Neural Network by Temporal Model Calibration](https://proceedings.mlr.press/v267/yan25c.html). *ICML*, PMLR 267, 70289–70308.
8. Liang, X., Wu, L., Li, J., Wang, Y., Meng, Q., Qin, T., Chen, W., Zhang, M., and Liu, T.-Y. (2021). [R-Drop: Regularized Dropout for Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html). *Advances in Neural Information Processing Systems*, 34.
9. Shrestha, S. B., and Orchard, G. (2018). [SLAYER: Spike Layer Error Reassignment in Time](https://proceedings.neurips.cc/paper_files/paper/2018/hash/82f2b308c3b01637c607ce05f52a2fed-Abstract.html). *Advances in Neural Information Processing Systems*, 31.
10. Yin, B., Corradi, F., and Bohté, S. M. (2021). [Accurate and efficient time-domain classification with adaptive spiking recurrent neural networks](https://www.nature.com/articles/s42256-021-00397-w). *Nature Machine Intelligence*, 3, 905–913.
11. Tiwari, A., and Chauhan, A. (2025). [Local Timescale Gates for Timescale-Robust Continual Spiking Neural Networks](https://arxiv.org/abs/2510.12843). arXiv preprint 2510.12843.
12. Mihalaş, Ş., and Niebur, E. (2009). [A Generalized Linear Integrate-and-Fire Neural Model Produces Diverse Spiking Behaviors](https://neuroscience.jhu.edu/files2/publications_Niebur_E_nihms211651.pdf). *Neural Computation*, 21(3), 704–718.
13. Shaban, A., Bezugam, S. S., and Suri, M. (2021). [An adaptive threshold neuron for recurrent spiking neural networks with nanodevice hardware implementation](https://www.nature.com/articles/s41467-021-24427-8). *Nature Communications*, 12, 4234.
14. Zuo, L., Ding, Y., Jing, M., Yang, K., and Deng, H. (2026). [Learning spatio-temporal consistency in spiking neural networks by self-distillation](https://www.sciencedirect.com/science/article/pii/S0031320326000713). *Pattern Recognition*, 175, 113108.
15. Sun, K., Duan, P., Huang, Y., Zhang, G., Smith, B., Gong, N., and Kuhlmann, L. (2026). [Not All Timesteps Matter Equally: Selective Alignment Knowledge Distillation for Spiking Neural Networks](https://ijcai.org/proceedings/2026/410). *IJCAI*, 3682–3690.

16. Cramer, B., Stradmann, Y., Schemmel, J., and Zenke, F. (2022). [The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks](https://arxiv.org/abs/1910.07407). *IEEE Transactions on Neural Networks and Learning Systems*, 33(7), 2744–2757.
17. Laguna, P., Mark, R. G., Goldberger, A. L., and Moody, G. B. (1997). [A database for evaluation of algorithms for measurement of QT and other waveform intervals in the ECG](https://physionet.org/content/qtdb/1.0.0/eval/). *Computers in Cardiology*, 24, 673–676.
18. Zheng, H., et al. (2024). [Temporal dendritic heterogeneity incorporated with spiking neural networks for learning multi-timescale dynamics](https://www.nature.com/articles/s41467-023-44614-z). *Nature Communications*, 15, 277.
19. Teeter, C., et al. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://www.nature.com/articles/s41467-017-02717-4). *Nature Communications*, 9, 709.
20. Yu, K., et al. (2025). [Temporal Separation with Entropy Regularization for Knowledge Distillation in Spiking Neural Networks](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_Temporal_Separation_with_Entropy_Regularization_for_Knowledge_Distillation_in_Spiking_CVPR_2025_paper.html). *CVPR*, 8806–8816.
21. Hirano, T., Kutsuzawa, K., Owaki, D., and Hayashibe, M. (2026). [Enhancing time scalability of spiking neural networks with dynamic time constants](https://www.nature.com/articles/s41598-025-34046-8). *Scientific Reports*, 16, 4027.
