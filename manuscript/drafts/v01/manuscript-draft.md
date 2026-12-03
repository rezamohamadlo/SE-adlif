# Design and Evaluation of Novel Adaptive Mechanisms for Spiking Neural Networks: A Comparative Study Across Neuromorphic and Biomedical Benchmarks

## Abstract

Adaptation introduces temporal state into spiking neurons, but additional adaptive mechanisms need not improve every temporal processing task. We investigate four extensions of a symplectic Euler adaptive leaky integrate-and-fire framework: activity-dependent mixing of fast and slow adaptation currents, temporal consistency regularization, independent spike feedback in two adaptation branches, and learnable activity-trace decays for dynamic thresholds. Each extension is compared with its direct parent across Spiking Heidelberg Digits with a fixed validation split (SHD*), Spiking Speech Commands (SSC), and an electrocardiogram classification task, using three matching training seeds. The evaluation combines classification accuracy and supervised cross-entropy with input statistics, temporal transformations, surrogate input sensitivities, constrained diagnostic input optimization, and computational measurements. Performance differences depend on the dataset, seed, and metric. In clean validation, learnable threshold-trace decays yield mean accuracy differences of +0.0613, +0.0134, and +0.4381 percentage points relative to dynamic thresholding on SHD*, SSC, and ECG, respectively, without establishing consistent superiority across seeds. Temporal-window permutation on SHD* and SSC substantially reduces absolute accuracy despite preserving channel event counts. Diagnostic input effects also depend strongly on which model selects the input. Reduced hidden spike counts do not consistently coincide with shorter recorded forward times. These findings support evaluating adaptation as a collection of distinct design choices whose practical effects require task-specific characterization. The analyses are exploratory and conditional on the available trained models; they do not establish causal feature mediation, independent test confirmation, or energy savings.

## 1 Introduction

Temporal processing in a spiking neural network depends on the state retained by its neurons as well as on its synaptic connections. A leaky integrate-and-fire neuron retains membrane state, while an adaptive neuron introduces additional feedback that changes its response to subsequent input. Such feedback can extend the dynamics available to a network. Adaptive spiking networks have consequently been studied for sequence learning and speech processing, including the use of slowly varying thresholds and coupled membrane–adaptation states. [Bellec et al., 2018](https://papers.neurips.cc/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html); [Bittar and Garner, 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full).

The numerical realization of those states matters. Baronig et al. examine how symplectic Euler discretization changes the stability and temporal behavior of adaptive leaky integrate-and-fire neurons, motivating SE-adLIF as the foundation of the present study. Their analysis connects adaptive dynamics with temporal processing. It leaves a separate design question: within a common SE-adLIF implementation, how do changes to adaptation mixing, branch feedback, activity-dependent thresholds, and temporal training objectives compare? [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z).

We address this question through four mechanisms with different intervention points. AMT modulates the mixture of two adaptation currents using recent layer activity. MT-TC adds an output consistency penalty during training while retaining the MT inference architecture. SA-MT separates the spike-feedback strengths of the fast and slow adaptation currents. LT-DTH learns the decay factors of the activity traces that control a dynamic threshold. Table 2 identifies the change made relative to each direct parent.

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

Mihalaş and Niebur's generalized integrate-and-fire model allows several spike-induced currents, each with its own decay and spike-triggered update. In SA-MT, the experimental change is to untie the fast and slow spike coefficients of MT while retaining the shared voltage-dependent drive and the same mixing rule. This makes the role of separate spike feedback a specific parent-controlled comparison. [Mihalaş and Niebur, 2009](https://neuroscience.jhu.edu/files2/publications_Niebur_E_nihms211651.pdf).

Shaban et al.'s DEXAT model uses two exponential traces of a neuron's own spikes in its firing threshold. LT-DTH learns two bounded decay factors shared within a layer and applied to traces of the layer's preceding spike fraction. The traces enter the inherited DTH controller through a slow-rate deviation and the absolute difference between the fast and slow traces. This specifies both the signal that is filtered and the threshold mechanism in which the learned decays are evaluated. [Shaban et al., 2021](https://www.nature.com/articles/s41467-021-24427-8).

### 2.3 Temporal objectives and distribution consistency

Temporal Efficient Training changes how supervision is applied over SNN timesteps, and Temporal Model Calibration adjusts temporal logit gradients to address temporal miscalibration. These are precedents for changing an SNN's temporal optimization behavior without defining an entirely new neuron. MT-TC instead penalizes Jensen–Shannon divergence between adjacent, overlapping windows of output probabilities, subject to label and mask eligibility. Its comparison with MT therefore includes an intentional objective difference. [Deng et al., 2022](https://openreview.net/pdf?id=_XNtisL32jv); [Yan et al., 2025](https://proceedings.mlr.press/v267/yan25c.html).

Temporal self-distillation provides a closer comparison. Zuo et al. use a longer training sequence to form an implicit temporal teacher. Sun et al. reweight teacher-based temporal alignment using confidence and inter-timestep similarity, motivated by the fact that class evidence evolves over time. Outside SNNs, R-Drop aligns outputs from two dropout realizations with bidirectional Kullback–Leibler divergence. MT-TC uses symmetric Jensen–Shannon divergence between adjacent windows of a single forward pass. Its label mask restricts comparisons to valid, same-label windows. Within those windows, consistency may still suppress useful changes in class evidence, which motivates examining window-level accuracy and CE alongside agreement. [Zuo et al., 2026](https://www.sciencedirect.com/science/article/pii/S0031320326000713), [Sun et al., 2026](https://ijcai.org/proceedings/2026/410), [Liang et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html).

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

## Appendix A. Planned figures and tables

### A.1 Figures

| Figure | Content and first reference | Source and status |
|---|---|---|
| 1 | Parent and variant overview, §1 | Equations 1–18 and Table 2. Schematic planned. |
| 2 | AMT activity traces and current mixture, §3.3 | Equations 6–9 and the preserved AMT implementation. Schematic planned. |
| 3 | MT-TC windows, label mask, and JS penalty, §3.4 | Equations 10–12 and the preserved temporal consistency loss. Schematic planned. |
| 4 | Independent fast and slow spike feedback in SA-MT, §3.5 | Equations 7 and 13–14 and the preserved SA-MT implementation. Schematic planned. |
| 5 | Learned activity decays in the DTH threshold controller, §3.6 | Equations 8 and 15–18 and the preserved DTH and LT-DTH implementations. Schematic planned. |
| 6 | Classification accuracy by dataset, pair, and training seed, §5 | Stage-8 validation and historical test per-seed tables. Data available. Publication layout pending. |
| 7 | Hidden spike activity, estimated operations, and recorded forward time, §6 | Stage-8 activity extents, cost records, and paired cost differences. Data available. Publication layout pending. |
| 8 | Temporal scaling, permutation, deletion, and diagnostic input sensitivity, §7 | Finalized permutation summary, stage-8 interventions, stage-7 gradient profiles, and both optimization origins. Saved plots and tables available. Publication panels pending. |

### A.2 Tables

| Table | Content and first reference | Source and status |
|---|---|---|
| 1 | Prior designs and mechanism distinctions, §2.4 | Primary papers cited in §2. Drafted. |
| 2 | Structural and parameter differences from the direct parent, §3.7 | Preserved implementations and stage-8 parameter counts. Drafted. |
| 3 | Datasets, preprocessing, training, seeds, and numerical modes, §4 | Paper baseline, study manifests, and checkpoint-associated resolved configurations. Assembly pending. |
| 4 | Accuracy and paired variant-minus-parent gaps, §5 | Stage-8 aggregates, validation per-seed records, and historical test per-seed records. Assembly pending. |
| 5 | Supervised CE and parent-minus-variant benefit, §5 | Stage-8 validation per-seed and aggregate records. Assembly pending. |
| 6 | Parameter counts, spike activity, operation estimates, and descriptive timing, §6 | Stage-8 cost records, activity extents, and paired cost differences. Assembly pending. |
| 7 | Temporal scaling at 0.9 and 1.1, §7 | Stage-8 intervention summaries and dataset-specific evidence. Assembly pending. |
| 8 | Window permutation at 5, 10, and 20 frames, §7 | Finalized SHD* and SSC permutation summary, including absolute accuracy, absolute CE, and per-seed benefit. Assembly pending. |
| 9 | Random 10% event deletion, §7 | Stage-8 interventions and the original paired evaluation packages. Assembly pending. |
| 10 | Optimized inputs versus matched random controls, §7 | Stage-7 and stage-8 summaries for both parent- and variant-selected inputs. Assembly pending. |

The stage-8 synthesis supplies the ordinary performance, cost, and intervention tables. The finalized temporal-permutation package supplies the 24 SHD*/SSC dataset–pair–width groups. The stage-7 gradient and input-optimization analyses use fixed diagnostic cohorts.

The stage-8 files are under `adaptation_stage8_synthesis_v1` in the repository's experiment results. They include `VALIDATION_PER_SEED.csv`, `COST_AND_TEST_PER_SEED.csv`, `AGGREGATES.json`, `ACTIVITY_EXTENTS.csv`, `COST_RECORDS.json`, `PAIRED_COST_DIFFERENCES.csv`, and `INTERVENTIONS.csv`. The permutation source is `SUMMARY.json` in `adaptation_temporal_permutation_finalized_v1`. The stage-7 gradient figures are in the suite's `presentation_v1` folder, and the two selection origins are summarized in `origin_controls_v1/ORIGIN_ROLE_SUMMARY.csv`.
