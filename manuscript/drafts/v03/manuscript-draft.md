# Design and Comparative Evaluation of Four Adaptive Extensions for Spiking Neural Networks Across Neuromorphic and Biomedical Benchmarks

## Abstract

Spiking neural networks can incorporate temporal adaptation in their neuronal dynamics or their training objective. We study four extensions of the symplectic Euler adaptive leaky integrate-and-fire (SE-adLIF) framework. AMT mixes fast and slow adaptation currents according to recent layer activity. MT-TC regularizes the consistency of neighboring output windows during training. SA-MT learns separate spike-feedback coefficients for the two adaptation currents. LT-DTH learns activity-trace decays within a dynamic-threshold controller. We compare these extensions with their direct parents and a locally trained SE-adLIF reference on Spiking Heidelberg Digits with a fixed validation split (SHD*), Spiking Speech Commands (SSC), and electrocardiogram (ECG) classification. The main comparisons use five matched training seeds and measure accuracy, supervised cross-entropy, hidden-layer spike activity, and computational cost. On untransformed validation inputs, mean parent-relative accuracy differences ranged from −0.30 to +0.26 percentage points across the four extensions and three datasets. All nominal paired 95% test intervals for accuracy and cross-entropy included zero. Earlier test scores were available during development. Complementary three-seed analyses show that window permutation reduced speech classification accuracy and that the relative response to optimized inputs depended on which model selected them. Together, the comparisons show that the measured effects of added adaptation depend on the dataset, evaluation metric, and form of adaptation.

## 1 Introduction

Spiking neural networks process sequences through the interaction of synaptic inputs and the state retained by their neurons. In adaptive leaky integrate-and-fire networks, additional state changes how recent activity affects subsequent responses. Adaptive spiking models have been studied in sequence learning and speech recognition, where information is distributed over time. [Bellec et al., 2018](https://papers.neurips.cc/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html) · [Bittar and Garner, 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full)

Baronig et al. showed how symplectic Euler discretization affects the stability and temporal dynamics of coupled membrane and adaptation states. Their SE-adLIF model provides a common starting point for examining changes to those dynamics. In this study, we ask how the location and form of a temporal adaptation mechanism affect classification and computational outcomes across tasks. We compare changes to adaptation-current mixing, spike feedback, dynamic thresholds, and the temporal training objective within the shared SE-adLIF framework. [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z)

Figure 1 shows how the four extensions relate to the published architecture. MT and DTH are separate developments from the locally implemented SE-adLIF reference. MT uses fast and slow adaptation currents with a learned mixture that stays fixed within a sequence. DTH uses a single adaptation current and an activity-dependent firing threshold. AMT makes the MT mixture responsive to recent layer activity. MT-TC adds a Jensen–Shannon consistency penalty between adjacent, overlapping output windows during training and uses the MT architecture at inference. SA-MT gives the two MT adaptation currents independent spike-feedback coefficients. LT-DTH learns the decays of the fast and slow layer-activity traces in the DTH threshold controller. Each comparison uses independently trained models with matched training seeds.

![SE-adLIF branches into MT and DTH. MT has three extensions, AMT, MT-TC and SA-MT. LT-DTH extends DTH.](../v02/figures/01-model-lineage.png)

**Figure 1.** Lineage of the SE-adLIF reference, the two parent models, and the four adaptive extensions. The upper branches show the development of MT and DTH from SE-adLIF. The lower branches identify the parent for each extension.

The main comparison evaluates seven models on three datasets using five matched training seeds. SHD* reserves a fixed 20% of the official Spiking Heidelberg Digits training set for validation. SSC uses the official Spiking Speech Commands validation set. The ECG task uses a fixed validation subset of the training recordings. Untransformed Validation uses these inputs without diagnostic perturbations, and validation accuracy selects the checkpoint for each run. We report the ordinary test results separately. The test comparisons are exploratory because earlier test results were available during development. We examine classification accuracy and supervised cross-entropy alongside parameter counts, hidden-layer spike activity, estimated operation counts, and recorded forward time. [Five-seed results](five-seed-results.md)

The comparative results differ across tasks and metrics. For example, SA-MT had lower validation accuracy than MT in all five SSC runs. On ECG, it had the highest mean ordinary test accuracy among the seven models, while its paired test accuracy interval against MT included zero. On SSC, LT-DTH had fewer mean hidden spikes per sequence than DTH, and its mean forward time was longer in the recorded measurement sessions. These comparisons motivate reporting seed variation and evaluating performance, activity, and timing together. [Paired performance and spike activity](five-seed-results.md)

To examine how temporal input structure relates to differences between models, we complement the five-seed comparisons with existing three-seed diagnostic analyses. We relate input descriptors to paired cross-entropy differences and examine model responses to temporal rescaling, window permutation, and event deletion. We also evaluate surrogate-gradient sensitivities and constrained diagnostic inputs. The associations describe the observed cohorts, and the intervention results depend on the form of the perturbation and, for optimized inputs, which model selected it. [Input feature evidence](contribution-4-evidence.md) · [Diagnostic synthesis](../../../results/experiments/adaptation_stage8_synthesis_v1/SUMMARY.md) · [Window permutation evidence](../../../results/experiments/adaptation_temporal_permutation_finalized_v1/SUMMARY.json)

1. **Systematic design of four adaptive extensions.** We implement activity-dependent current mixing, temporal consistency regularization, branch-specific spike feedback, and learnable activity-trace decays within a common SE-adLIF framework.
2. **Controlled parent-based evaluation across three tasks.** We compare each extension with its direct parent and include SE-adLIF as a shared reference. Five matched training seeds support the primary comparison of accuracy, supervised cross-entropy, parameters, hidden spike activity, and estimated computational cost.
3. **Characterization across tasks and evaluation metrics.** We report seed-level paired differences and summarize where changes in accuracy, cross-entropy, spike activity, and recorded forward time agree or diverge.
4. **Exploratory analysis of temporal input characteristics and model sensitivity.** We examine associations between input descriptors and paired performance differences, alongside temporal transformations, surrogate-gradient profiles, and constrained input optimization evaluated on the parent and variant.

## 2 Background and Related Work

### 2.1 Adaptive dynamics in spiking networks

Adaptive spiking models augment the membrane state with variables that alter the response to subsequent input. Bellec et al. used neuronal adaptation in recurrent spiking networks for tasks with longer temporal dependencies. Bittar and Garner evaluated spiking architectures with surrogate-gradient training for speech command recognition. Baronig et al. examined the stability and temporal processing of coupled membrane and adaptation dynamics under symplectic Euler discretization. We use their SE-adLIF membrane–adaptation update order as the common starting point for the model families in Figure 1. [Bellec et al., 2018](https://papers.neurips.cc/paper_files/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html) · [Bittar and Garner, 2022](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full) · [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z)

### 2.2 AMT and local timescale gating

LT-Gate provides a precedent for combining fast and slow neuronal states with a learned gate. Its membrane readout in Eq. (3) is a weighted combination of two leaky membrane compartments, with a learned mixing coefficient defined per neuron or feature channel. AMT mixes two adaptation currents that feed back into a single membrane state. The preceding spike fraction of each layer and input sequence updates two activity traces. Their fast–slow difference shifts the mixing logit through a learned gain for each neuron, so the mixture can vary within a sequence. The comparison with MT evaluates this activity dependence within the same two-current architecture. [Deep et al., 2026, arXiv v2, Section 2.1](https://arxiv.org/html/2510.12843v2)

### 2.3 MT-TC and temporal alignment objectives

Temporal Efficient Training applies supervision at individual timesteps, and Temporal Model Calibration rescales temporal logit gradients. Distillation methods provide a separate way to guide time-resolved outputs. Yu et al. apply teacher supervision to separated temporal logits with entropy regularization. Zuo et al. form an implicit temporal teacher by extending the training sequence. Sun et al. use confidence and compatibility scores to weight source timesteps in their selective temporal alignment component. [Deng et al., 2022](https://arxiv.org/abs/2202.11946) · [Yan et al., 2025](https://proceedings.mlr.press/v267/yan25c.html) · [Yu et al., 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_Temporal_Separation_with_Entropy_Regularization_for_Knowledge_Distillation_in_Spiking_CVPR_2025_paper.pdf) · [Zuo et al., 2026](https://www.sciencedirect.com/science/article/pii/S0031320326000713) · [Sun et al., 2026](https://ijcai.org/proceedings/2026/410)

MT-TC compares two distributions from the same forward pass. It applies a softmax at each frame, averages the resulting probabilities within five-frame windows, and computes symmetric Jensen–Shannon divergence between adjacent windows shifted by one frame. A pair contributes only when every frame in both windows has a valid target and the same class label. Eligible pairs receive equal weight and both distributions contribute gradients. The term supplements the supervised loss during training. Inference uses the MT architecture, and evaluation reports supervised cross-entropy.

### 2.4 SA-MT and spike-triggered currents

Generalized integrate-and-fire models establish a precedent for multiple spike-triggered currents with separate decay and spike-update parameters. Mihalaş and Niebur allow several internal currents with individual dynamics, and the GLIF3 model studied by Teeter et al. adds two after-spike currents at distinct timescales to the membrane equation. SA-MT unties the spike-feedback coefficient in the two adaptation currents already present in MT. Both branches retain the shared voltage-dependent drive, their inherited decays, and the same neuron-specific mixing rule. The comparison with MT evaluates the effect of this specific change in parameter sharing. [Mihalaş and Niebur, 2009, Eqs. (2.1)–(2.2)](https://neuroscience.jhu.edu/files2/publications_Niebur_E_nihms211651.pdf) · [Teeter et al., 2018, Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC5818568/)

### 2.5 LT-DTH and dual-timescale adaptive thresholds

DEXAT forms a neuron’s threshold by adding two exponentially filtered traces of its own spikes to a baseline threshold. LT-DTH uses two traces of the preceding layer spike fraction, computed separately for each input sequence. It learns two bounded decay factors per layer in strictly ordered fast and slow ranges. The inherited DTH controller uses the slow trace’s deviation from a target activity and the magnitude of the fast–slow trace difference to set a bounded threshold. Training determines the decay factors, while the traces and thresholds evolve during inference. The LT-DTH comparison therefore concerns learning the rates of DTH’s layer-activity traces. [Shaban et al., 2021, Eqs. (3)–(5)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8270926/)

Table 1 summarizes the technical distinctions. The empirical comparisons evaluate each extension against the direct parent that shares its training and evaluation protocol, with the auxiliary training penalty as the intended change for MT-TC.

**Table 1.** Related designs and the changes evaluated within the SE-adLIF framework.

| Extension | Related design | Direct parent | Change evaluated |
| --- | --- | --- | --- |
| AMT | LT-Gate learns a mixture of two membrane compartments | MT | Recent layer activity modulates the mixture of two adaptation currents |
| MT-TC | Temporal distillation uses teacher signals or selectively weighted timesteps | MT | Symmetric Jensen–Shannon loss between adjacent, overlapping windows with valid matching labels |
| SA-MT | Generalized integrate-and-fire models use separate spike-induced currents | MT | Separate spike coefficients within the existing currents, with shared voltage drive and mixing rule |
| LT-DTH | DEXAT adds two traces of a neuron’s own spikes to its firing threshold | DTH | Learn the ordered decay factors of the two layer-activity traces that enter the DTH controller |

### 2.6 Surrogate gradients in input sensitivity analysis

SLAYER provides a precedent for propagating learning signals through spike generation. In this implementation, the forward pass emits hard spikes and the backward pass uses a smooth surrogate derivative. The input-gradient profiles describe sensitivity of the saved supervised loss under that surrogate and with model weights fixed. The temporal transformation experiments provide complementary evidence by changing actual inputs and recording the resulting model outputs. [Shrestha and Orchard, 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/82f2b308c3b01637c607ce05f52a2fed-Abstract.html) · [Diagnostic synthesis](../../../results/experiments/adaptation_stage8_synthesis_v1/SUMMARY.md)

## 3 Proposed Adaptive Mechanisms

### 3.1 SE-adLIF reference

For one layer, $\mathbf{x}_t$ is the input, $\mathbf{z}_t$ is the binary spike vector, $\widetilde{\mathbf{u}}_t$ and $\mathbf{u}_t$ are the pre-reset and post-reset membrane states, and $\mathbf{w}_t$ is the adaptation current. The symbol $\odot$ denotes elementwise multiplication, and $\mathbf{1}$ denotes a vector of ones of the appropriate dimension.

$$
\mathbf{I}_t=\mathbf{W}\mathbf{x}_t+\mathbf{d}+\mathbf{R}\mathbf{z}_{t-1}. \tag{1}
$$

Here $\mathbf{W}$ and $\mathbf{R}$ are feed-forward and recurrent weights, and $\mathbf{d}$ is the bias. The membrane integrates the current and previous adaptation state.

$$
\widetilde{\mathbf{u}}_t=\boldsymbol{\alpha}\odot\mathbf{u}_{t-1}
+(\mathbf{1}-\boldsymbol{\alpha})\odot(\mathbf{I}_t-\mathbf{w}_{t-1}). \tag{2}
$$

$$
\mathbf{z}_t=H(\widetilde{\mathbf{u}}_t-\boldsymbol{\theta}),\qquad
\mathbf{u}_t=(\mathbf{1}-\mathbf{z}_t)\odot\widetilde{\mathbf{u}}_t
+\mathbf{z}_t\odot\mathbf{u}_{\mathrm{rest}}. \tag{3}
$$

$$
\mathbf{w}_t=\boldsymbol{\beta}\odot\mathbf{w}_{t-1}
+(\mathbf{1}-\boldsymbol{\beta})\odot q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}\odot\mathbf{z}_t). \tag{4}
$$

The spike function $H$ is one for positive arguments and zero otherwise. The reference uses threshold 1 and zero resting potential. The coefficients $\mathbf{a}$ and $\mathbf{b}$ couple the adaptation drive to the current post-reset voltage and spike, and $q$ sets the drive scale. Using the current voltage and spike in Eq. (4) preserves the implemented symplectic update order. The membrane and adaptation decay factors are $\alpha_j=\exp(-\Delta/\tau_{u,j})$ and $\beta_j=\exp(-\Delta/\tau_{w,j})$. The numerical increment $\Delta$ is expressed in model units.

The reset uses a detached copy of the spike during backpropagation. The spike in the adaptation drive carries the surrogate derivative

$$
g(v)=\frac{c\kappa}{2}\exp(-\kappa|v|), \tag{5}
$$

where $v$ is the spike argument, $c$ is the surrogate scale, and $\kappa$ controls its sharpness. The forward spike remains binary. The readout is a nonspiking leaky integrator.

### 3.2 MT and activity-dependent mixing in AMT

MT replaces $\mathbf{w}_{t-1}$ in Eq. (2) with the mixture $\mathbf{A}_{t-1}$ of a fast and a slow current. The sigmoid $\sigma$ maps the neuron-specific logit vector $\boldsymbol{\ell}$ to its mixing weights.

$$
\mathbf{m}=\sigma(\boldsymbol{\ell}),\qquad
\mathbf{A}_{t-1}=\mathbf{m}\odot\mathbf{w}^{f}_{t-1}
+(\mathbf{1}-\mathbf{m})\odot\mathbf{w}^{s}_{t-1}. \tag{6}
$$

$$
\mathbf{w}^{k}_t=\boldsymbol{\beta}_k\odot\mathbf{w}^{k}_{t-1}
+(\mathbf{1}-\boldsymbol{\beta}_k)\odot q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}\odot\mathbf{z}_t),
\qquad k\in\{f,s\}. \tag{7}
$$

The decays $\boldsymbol{\beta}_f$ and $\boldsymbol{\beta}_s$ have separate parameterizations. The two branches share $\mathbf{a}$, $\mathbf{b}$, and $q$. Training learns $\mathbf{m}$, which remains constant over each sequence.

AMT filters the preceding spike fraction $\bar z_{t-1}$ of the current layer over $N$ neurons. The traces $r^f$ and $r^s$ start at zero and use fixed decay factors $\rho_f=0.90$ and $\rho_s=0.99$.

$$
\bar z_{t-1}=\frac{1}{N}\sum_{j=1}^{N}z_{t-1,j},\qquad
r^k_t=\rho_k r^k_{t-1}+(1-\rho_k)\bar z_{t-1},\qquad k\in\{f,s\}. \tag{8}
$$

$$
\mathbf{m}_t=\sigma\!\left(\boldsymbol{\ell}+\mathbf{g}(r^f_t-r^s_t)\right). \tag{9}
$$

AMT substitutes $\mathbf{m}_t$ for $\mathbf{m}$ in Eq. (6) and retains the branch updates in Eq. (7). The traces are specific to each layer and input sequence. The learned gain $\mathbf{g}$ is neuron-specific and starts at zero, so the initial mixture follows the MT rule. Figure 2 shows how recent activity enters the mixing calculation.

![Previous layer activity drives two traces whose difference modulates the adaptation-current mixture.](../v02/figures/02-amt-activity.png)

**Figure 2.** AMT uses the difference between activity traces to modulate the learned current mixture. Equation (8) expresses layer activity as a fraction.

### 3.3 MT-TC and the supervised objective

MT-TC uses the MT state equations and adds a term to the training loss. Let $\mathbf{o}_{n,t}$ be the readout for sample $n$ at time $t$. From each readout, compute frame probabilities and their mean over a window of width $K$ starting at $s$.

$$
\mathbf{p}_{n,t}=\mathrm{softmax}(\mathbf{o}_{n,t}),\qquad
\overline{\mathbf{p}}_{n,s}=\frac{1}{K}\sum_{t=s}^{s+K-1}\mathbf{p}_{n,t}. \tag{10}
$$

Adjacent windows start one step apart. For distributions $\mathbf{p}$ and $\mathbf{q}$, let $\mathbf{h}=(\mathbf{p}+\mathbf{q})/2$. Their Jensen–Shannon divergence is

$$
\mathrm{JS}(\mathbf{p},\mathbf{q})=\frac12\mathrm{KL}(\mathbf{p}\Vert\mathbf{h})
+\frac12\mathrm{KL}(\mathbf{q}\Vert\mathbf{h}). \tag{11}
$$

The block map assigns a target to each frame. The set $\mathcal E$ contains adjacent window pairs whose frames all carry the same valid target label. Every eligible pair contributes equally across the batch. With $K=5$ and $\lambda=0.1$, the objective is

$$
\mathcal L_{\mathrm{TC}}=
\frac{\sum_{(n,s)\in\mathcal E}\mathrm{JS}(\overline{\mathbf{p}}_{n,s},\overline{\mathbf{p}}_{n,s+1})}
{\max(1,|\mathcal E|)},\qquad
\mathcal L=\mathcal L_{\mathrm{sup}}+\lambda\mathcal L_{\mathrm{TC}}. \tag{12}
$$

An empty eligible set yields a zero penalty. Figure 3 shows the overlap and label eligibility rule. The five-frame window spans 20 ms in speech and five model steps in ECG. Evaluation uses the supervised objective alone.

![Two five-frame windows overlap by four frames and contribute to the JS penalty if their labels agree.](../v02/figures/03-mt-tc-windows.png)

**Figure 3.** MT-TC compares the mean probability vectors of adjacent eligible windows during training.

Let $\mathcal T_{n,b}$ be the set of frames assigned to block $b$ by the saved block map. The supervised score vector is

$$
\mathbf{s}_{n,b}=
\begin{cases}
\sum_{t\in\mathcal T_{n,b}}\mathrm{softmax}(\mathbf{o}_{n,t}), & \text{SHD*},\\
|\mathcal T_{n,b}|^{-1}\sum_{t\in\mathcal T_{n,b}}\mathbf{o}_{n,t}, & \text{SSC},\\
\sum_{t\in\mathcal T_{n,b}}\mathbf{o}_{n,t}, & \text{ECG}.
\end{cases} \tag{13}
$$

For the set $\mathcal V$ of valid target blocks and target class $y_{n,b}$, the supervised CE is

$$
\mathcal L_{\mathrm{sup}}=\frac{1}{|\mathcal V|}\sum_{(n,b)\in\mathcal V}
\left[\log\sum_{j}\exp(s_{n,b,j})-s_{n,b,y_{n,b}}\right]. \tag{14}
$$

In SHD*, the sum of frame softmax vectors is the score passed to CE. The ordinary scores use the saved burn-in and padding masks. CE values are compared within each dataset because the temporal aggregations differ.

### 3.4 Independent spike feedback in SA-MT

SA-MT uses the MT mixture in Eq. (6). In Eq. (7), the fast branch uses $\mathbf{b}_f$ and the slow branch uses $\mathbf{b}_s$ in the spike term, so their drives are

$$
\mathbf{D}^{k}_t=q(\mathbf{a}\odot\mathbf{u}_t+\mathbf{b}_k\odot\mathbf{z}_t),
\qquad k\in\{f,s\}. \tag{15}
$$

The slow spike coefficient is initialized from the fast coefficient. Both then learn within the inherited parameter bounds. The voltage drive remains shared, and the branch decays and mixture follow MT. Figure 4 distinguishes the parent’s shared coefficient from the separate coefficients of SA-MT.

![MT shares its spike-feedback coefficient and SA-MT learns a separate slow-branch coefficient.](../v02/figures/04-sa-mt-feedback.png)

**Figure 4.** SA-MT separates the spike coefficients while retaining the shared voltage drive and the inherited mixture.

### 3.5 DTH and learnable activity-trace decays in LT-DTH

DTH retains one adaptation current and replaces the threshold in Eq. (3). It uses the activity-trace recurrence in Eq. (8), initializing both traces at target activity $r_*=0.05$. The threshold for neuron $j$ is

$$
\theta_{t,j}=\theta_{\min}+(\theta_{\max}-\theta_{\min})
\sigma\!\left(\ell^\theta_j+h(r^s_t-r_*)-v|r^f_t-r^s_t|\right). \tag{16}
$$

The bounds are $\theta_{\min}=0.5$ and $\theta_{\max}=1.5$. The neuron-specific logit $\ell^\theta_j$ sets the initial threshold to 1, and the learned layer gains $h$ and $v$ start at zero and are constrained to $[0,5]$. DTH fixes the trace decays at 0.90 and 0.99. LT-DTH learns two scalar logits per layer and maps them to nonoverlapping ranges using

$$
\rho_k=L_k+(U_k-L_k)\sigma(\eta_k),\qquad
\eta_k^{(0)}=\log\frac{\rho_k^{(0)}-L_k}{U_k-\rho_k^{(0)}},\qquad k\in\{f,s\}. \tag{17}
$$

The bounds are $[L_f,U_f]=[0.50,0.98]$ and $[L_s,U_s]=[0.985,0.9995]$. The initialization recovers the corresponding DTH decay $\rho_k^{(0)}$. The ranges keep the fast decay below the slow decay. Figure 5 shows how these traces enter the bounded threshold. Their e-folding duration is $-\delta_{\mathrm{frame}}/\log\rho_k$, reported in milliseconds for speech and in model steps for ECG.

![LT-DTH learns both activity-trace decays in the inherited DTH threshold controller.](../v02/figures/05-lt-dth-threshold.png)

**Figure 5.** DTH filters the preceding layer spike fraction with fixed decays. LT-DTH learns the decays within ordered ranges and retains the threshold expression in Eq. (16).

### 3.6 Changes tested against each parent

Table 2 identifies what changes at inference and what changes during training. $N_1$ and $N_2$ are the two hidden widths. The AMT activity traces have one mathematical value per layer and sequence, broadcast across neurons in the implementation.

**Table 2.** Structural changes and additional parameters relative to the direct parent.

| Extension | Parent | Change | Added inference-model parameters | Added recurrent state |
| --- | --- | --- | --- | --- |
| AMT | MT | Activity-dependent mixture of two currents | $N_1+N_2$ | Two activity traces per layer and sequence |
| MT-TC | MT | Adjacent-window JS training penalty | 0 | 0 |
| SA-MT | MT | Separate slow-branch spike coefficient | $N_1+N_2$ | 0 |
| LT-DTH | DTH | Two learned activity-trace decays per layer | 4 | 0 |

## 4 Experimental Setup

### 4.1 Datasets and splits

Spiking Heidelberg Digits (SHD) comprises cochlea-encoded recordings of 20 spoken-digit classes. Following the SHD* convention, we reserve 20% of the official training partition for validation and select checkpoints on that subset. With split seed 42, there are 6,525 training and 1,631 validation recordings. The 2,264 official test recordings are used for final scoring. In the published terminology, SHD without the asterisk denotes test-based epoch selection, while SHD* uses training-derived validation. The asterisk denotes the evaluation protocol on the same underlying dataset. The local holdout samples individual recordings. [Cramer et al., 2022](https://arxiv.org/abs/1910.07407) · [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z)

Spiking Speech Commands uses 35 classes and the official training, validation, and test partitions. For both speech datasets, preprocessing maps 700 input channels to 140 and pools events into 4-ms frames. The first ten frames are excluded from scored targets. The stored minimum sequence lengths are 250 frames for SHD* and 300 for SSC. Ordinary scoring follows the saved mask, including minimum-length padding where the score mask retains it. The input descriptors and permutation analysis define their support using physical frames. [Heidelberg dataset release](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/)

The ECG task uses event-encoded QT Database sequences from the benchmark used by Yin et al. and Baronig et al. Each stored sequence has 1,301 model steps and four signed event channels. The model predicts one of six labels per step. A fixed seed-42 split of the 618 training sequences gives 588 for training and 30 for validation. The saved test set contains 141 sequences. Argmax gives the class label at each step, assigning class 0 to all-zero label vectors under the saved policy. The ECG time unit is a model step. The stored sequences lack verified patient identities, so the split and comparisons are defined at the sequence level. [QT Database](https://physionet.org/content/qtdb/1.0.0/) · [Yin et al., 2021](https://www.nature.com/articles/s42256-021-00397-w) · [Baronig et al., 2025](https://www.nature.com/articles/s41467-025-60878-z)

### 4.2 Architecture and training

The seven models have two recurrent spiking hidden layers followed by a nonspiking leaky-integrator readout. Within a dataset, the models use the same hidden widths, input preprocessing, optimizer, budget, and checkpoint rule. Both hidden layers use the mechanism assigned to the model. The inherited membrane and adaptation time-constant ranges are 5–25 and 60–300 in model units. MT and its extensions also use a slow adaptation-current range of 300–600. The numerical integration increment is 1, the surrogate sharpness is 5, and the adaptation drive scale $q$ is 120.

Training uses Adam with $(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$, dropout 0.15, gradient clipping at 1.5, and a plateau scheduler with factor 0.9 and patience 9,999. Each run completes its full epoch budget. MT-TC adds the training penalty in Eq. (12). Table 3 gives the dataset-specific settings. The training seeds are 42, 123, 456, 789, and 1011, giving 105 distinct dataset–model–seed runs. Split seeds are fixed separately from training seeds. [Training configurations and checkpoint identities](evidence-map.json)

**Table 3.** Dataset splits, architectures and training settings.

| Setting | SHD* | SSC | ECG |
| --- | --- | --- | --- |
| Scored unit / classes | Recording / 20 | Recording / 35 | Labeled step / 6 |
| Train / validation / test sequences | 6,525 / 1,631 / 2,264 | 75,466 / 9,981 / 20,382 | 588 / 30 / 141 |
| Input channels / hidden widths / outputs | 140 / 360, 360 / 20 | 140 / 720, 720 / 35 | 4 / 36, 36 / 6 |
| Input unit / stored frames / burn-in | 4 ms / minimum 250 / 10 | 4 ms / minimum 300 / 10 | Model step / 1,301 / 0 |
| Batch / epochs / initial learning rate | 256 / 300 / 0.01 | 256 / 40 / 0.006 | 64 / 400 / 0.01 |
| Surrogate scale $c$ / readout time constant | 0.4 / 15 | 0.4 / 15 | 0.2 / 3 |
| Temporal score before CE | Sum of frame softmax vectors | Mean membrane scores | Sum of membrane scores per target block |

### 4.3 Checkpoint selection and quantitative comparisons

**Untransformed Validation** uses the saved preprocessing and scoring masks on the original validation inputs. For each run, the selected checkpoint maximizes validation accuracy. Its saved validation epoch supplies the Untransformed Validation accuracy and CE. Ordinary test scores come from evaluating the same checkpoint on the official test partition without test-time augmentation. Earlier ordinary test scores were available during development. We report these scores as descriptive benchmark comparisons and retain the distinction between validation selection and test scoring. The matched ECG reference uses the completed 400-epoch runs. Earlier ECG reference histories with different budgets or stopping rules are documented in the historical record. [Reference provenance](reference-evidence.md) · [Five-seed results](five-seed-results.md)

Within each dataset, the five-seed summaries report means and sample standard deviations. For a matched pair, the accuracy difference is variant minus parent in percentage points (pp). CE benefit is parent CE minus variant CE, so both contrasts are positive when the variant does better on the respective metric. The nominal two-sided 95% Student $t$ intervals use the five paired differences, with four degrees of freedom and no multiplicity adjustment. Their sampling unit is the matched training-seed pair on the fixed evaluation splits. They describe seed variation conditional on those splits.

### 4.4 Measurements and diagnostic protocols

Ordinary evaluation uses the saved float32 high matrix-multiplication mode. Cost records identify the NVIDIA RTX 4090, PyTorch 2.6.0 with CUDA 12.4, and the batch sizes in Table 3. Timing sums synchronized forward time across test batches and divides by the number of input sequences. It uses three passes through the batches after two warm-up forwards on the first batch and excludes loading, transfer, loss and prediction aggregation. The measurements span separate sessions and evaluator versions. The sample SD in the cost summaries describes variation across training-seed records. [Saved environments and metric definitions](five-seed-results.md#estimated-operations-and-saved-forward-time) · [Per-run provenance](evidence-map.json)

The input and output diagnostics use the earlier three-seed cohort (42, 123, 456) on validation data. Each pair receives identical perturbed inputs. The scaling factors are 0.9 and 1.1, and deletion removes 10% under the saved event budget rule. Deletion averages three paired realizations within recording and seed. Speech permutation uses windows of 5, 10, and 20 frames. The surrogate-gradient and constrained-input diagnostics use frozen model weights and highest matrix-multiplication precision with same-mode forward anchors. These numerical settings define those diagnostics, while ordinary scores retain the precision of the saved baseline runs. [Stage-8 synthesis](../../../results/experiments/adaptation_stage8_synthesis_v1/SUMMARY.md) · [Permutation scope](../../../results/experiments/adaptation_temporal_permutation_finalized_v1/POST_RUN_REVIEW.md)

## 5 Comparative Performance Analysis

### 5.1 Main performance across the seven models

Table 4 reports the checkpoint-selected Untransformed Validation and the ordinary test scores separately. On SHD*, DTH had the highest mean ordinary test accuracy (94.081%) and the lowest mean test CE (0.45892). On SSC, SE-adLIF and MT-TC both display 80.313% mean test accuracy, and the reference has the lower test CE (0.68742 versus 0.69371). On ECG, SA-MT has the highest mean test accuracy (88.403%) and the lowest mean test CE (0.31037). These are rankings of the observed cohort means.

**Table 4.** Untransformed Validation and ordinary test performance across the five matched training seeds. Entries are mean ± sample SD. Accuracy is in percent.

| Dataset | Model | n | Untransformed Validation accuracy (%) | Validation CE | Ordinary test accuracy (%) | Test CE |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 5 | 99.117 ± 0.166 | 0.06481 ± 0.01587 | 93.419 ± 0.709 | 0.55384 ± 0.08462 |
| SHD* | MT | 5 | 99.191 ± 0.110 | 0.07051 ± 0.01972 | 93.869 ± 1.052 | 0.50092 ± 0.13332 |
| SHD* | DTH | 5 | 99.080 ± 0.043 | 0.06516 ± 0.01128 | 94.081 ± 0.729 | 0.45892 ± 0.08665 |
| SHD* | AMT | 5 | 99.093 ± 0.126 | 0.06730 ± 0.01873 | 93.251 ± 1.586 | 0.55819 ± 0.20468 |
| SHD* | MT-TC | 5 | 99.191 ± 0.067 | 0.06460 ± 0.01072 | 93.763 ± 0.675 | 0.51315 ± 0.14964 |
| SHD* | SA-MT | 5 | 99.215 ± 0.205 | 0.06615 ± 0.01977 | 93.922 ± 0.471 | 0.51065 ± 0.07374 |
| SHD* | LT-DTH | 5 | 99.154 ± 0.235 | 0.06415 ± 0.01038 | 93.754 ± 0.735 | 0.53724 ± 0.13671 |
| SSC | SE-adLIF | 5 | 82.016 ± 0.206 | 0.61489 ± 0.01807 | 80.313 ± 0.262 | 0.68742 ± 0.01949 |
| SSC | MT | 5 | 82.114 ± 0.220 | 0.61933 ± 0.01495 | 80.027 ± 0.319 | 0.69909 ± 0.02309 |
| SSC | DTH | 5 | 81.741 ± 0.333 | 0.63350 ± 0.02046 | 79.935 ± 0.336 | 0.71229 ± 0.03189 |
| SSC | AMT | 5 | 82.060 ± 0.141 | 0.62277 ± 0.01558 | 80.261 ± 0.140 | 0.69838 ± 0.01756 |
| SSC | MT-TC | 5 | 82.158 ± 0.150 | 0.61633 ± 0.01269 | 80.313 ± 0.248 | 0.69371 ± 0.01397 |
| SSC | SA-MT | 5 | 81.813 ± 0.142 | 0.62918 ± 0.01258 | 79.985 ± 0.381 | 0.70651 ± 0.01565 |
| SSC | LT-DTH | 5 | 81.741 ± 0.220 | 0.62895 ± 0.01845 | 80.189 ± 0.212 | 0.69781 ± 0.01396 |
| ECG | SE-adLIF | 5 | 86.457 ± 0.549 | 0.37254 ± 0.01959 | 88.007 ± 0.325 | 0.32030 ± 0.00987 |
| ECG | MT | 5 | 86.469 ± 0.370 | 0.36853 ± 0.00689 | 88.135 ± 0.563 | 0.32074 ± 0.01388 |
| ECG | DTH | 5 | 86.316 ± 0.453 | 0.37069 ± 0.01479 | 87.861 ± 0.400 | 0.32586 ± 0.01011 |
| ECG | AMT | 5 | 86.602 ± 0.268 | 0.36652 ± 0.00461 | 87.856 ± 0.394 | 0.32639 ± 0.00878 |
| ECG | MT-TC | 5 | 86.285 ± 0.359 | 0.37535 ± 0.01386 | 87.949 ± 0.430 | 0.32060 ± 0.01270 |
| ECG | SA-MT | 5 | 86.612 ± 0.417 | 0.36509 ± 0.01615 | 88.403 ± 0.285 | 0.31037 ± 0.00676 |
| ECG | LT-DTH | 5 | 86.578 ± 0.320 | 0.36341 ± 0.01322 | 87.844 ± 0.654 | 0.32397 ± 0.01694 |

Validation accuracy and CE can also rank models differently. On SHD* and ECG, SA-MT has the highest mean validation accuracy, while LT-DTH has the lowest mean validation CE. In SSC, MT-TC has the highest mean validation accuracy and SE-adLIF has the lowest mean validation CE. Per-seed scores and paired comparisons of MT and DTH with SE-adLIF accompany the main tables. [Five-seed and per-seed evidence](five-seed-results.md)

### 5.2 Comparisons with direct parents

Table 5 gives the matched extension–parent contrasts. AMT's mean ordinary test difference relative to MT is −0.618 pp in SHD*, +0.234 pp in SSC, and −0.279 pp in ECG. On SHD*, the original three seeds favor MT in test accuracy and the two added seeds favor AMT. MT-TC has higher SSC test accuracy than MT in all five pairs, with a mean difference of +0.286 pp, while SSC test CE favors MT-TC in two pairs. Its mean test accuracy difference is negative in SHD* and ECG.

In SSC, all five Untransformed Validation accuracy differences for SA-MT versus MT favor MT, with a mean of −0.301 pp and a nominal interval of [−0.549, −0.052] pp. The corresponding interval for validation CE benefit contains zero. On ECG, SA-MT's mean test accuracy difference relative to MT is +0.268 pp and its mean CE benefit is +0.01036. Both test intervals contain zero. LT-DTH has positive mean validation CE benefits across the three datasets. Its mean test accuracy difference is +0.254 pp in SSC and negative in SHD* and ECG. The test intervals for both metrics include zero in all twelve extension–parent comparisons. [Paired seed-level scores](five-seed-results.md#paired-performance-by-seed)

**Table 5.** Matched extension–parent performance differences across five seeds. Positive accuracy differences and CE benefits favor the extension. Intervals are nominal paired 95% $t$ intervals.

| Dataset | Model / comparator | Split | Paired n | Accuracy difference (pp) | 95% interval (pp) | CE benefit | 95% interval (CE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | Validation | 5 | -0.098 ± 0.219 | [-0.370, +0.174] | +0.00320 ± 0.02998 | [-0.03403, +0.04043] |
| SHD* | AMT / MT | Test | 5 | -0.618 ± 2.225 | [-3.382, +2.145] | -0.05727 ± 0.26672 | [-0.38844, +0.27391] |
| SHD* | MT-TC / MT | Validation | 5 | +0.000 ± 0.130 | [-0.161, +0.161] | +0.00590 ± 0.01469 | [-0.01233, +0.02414] |
| SHD* | MT-TC / MT | Test | 5 | -0.106 ± 1.127 | [-1.506, +1.294] | -0.01223 ± 0.14442 | [-0.19154, +0.16709] |
| SHD* | SA-MT / MT | Validation | 5 | +0.025 ± 0.259 | [-0.297, +0.346] | +0.00435 ± 0.01994 | [-0.02041, +0.02912] |
| SHD* | SA-MT / MT | Test | 5 | +0.053 ± 1.361 | [-1.637, +1.743] | -0.00973 ± 0.12462 | [-0.16447, +0.14501] |
| SHD* | LT-DTH / DTH | Validation | 5 | +0.074 ± 0.272 | [-0.264, +0.411] | +0.00102 ± 0.01501 | [-0.01762, +0.01965] |
| SHD* | LT-DTH / DTH | Test | 5 | -0.327 ± 0.669 | [-1.157, +0.504] | -0.07832 ± 0.11970 | [-0.22694, +0.07031] |
| SSC | AMT / MT | Validation | 5 | -0.054 ± 0.326 | [-0.459, +0.351] | -0.00344 ± 0.02270 | [-0.03162, +0.02474] |
| SSC | AMT / MT | Test | 5 | +0.234 ± 0.338 | [-0.187, +0.654] | +0.00070 ± 0.02912 | [-0.03545, +0.03686] |
| SSC | MT-TC / MT | Validation | 5 | +0.044 ± 0.368 | [-0.412, +0.501] | +0.00300 ± 0.02165 | [-0.02389, +0.02989] |
| SSC | MT-TC / MT | Test | 5 | +0.286 ± 0.440 | [-0.261, +0.832] | +0.00538 ± 0.02599 | [-0.02689, +0.03764] |
| SSC | SA-MT / MT | Validation | 5 | -0.301 ± 0.200 | [-0.549, -0.052] | -0.00985 ± 0.01295 | [-0.02592, +0.00623] |
| SSC | SA-MT / MT | Test | 5 | -0.042 ± 0.665 | [-0.868, +0.784] | -0.00743 ± 0.03401 | [-0.04966, +0.03480] |
| SSC | LT-DTH / DTH | Validation | 5 | +0.000 ± 0.241 | [-0.299, +0.299] | +0.00454 ± 0.02687 | [-0.02881, +0.03790] |
| SSC | LT-DTH / DTH | Test | 5 | +0.254 ± 0.474 | [-0.334, +0.843] | +0.01448 ± 0.03366 | [-0.02732, +0.05627] |
| ECG | AMT / MT | Validation | 5 | +0.133 ± 0.307 | [-0.249, +0.514] | +0.00201 ± 0.00847 | [-0.00852, +0.01253] |
| ECG | AMT / MT | Test | 5 | -0.279 ± 0.602 | [-1.026, +0.468] | -0.00566 ± 0.01130 | [-0.01969, +0.00837] |
| ECG | MT-TC / MT | Validation | 5 | -0.184 ± 0.294 | [-0.549, +0.182] | -0.00682 ± 0.00871 | [-0.01763, +0.00399] |
| ECG | MT-TC / MT | Test | 5 | -0.187 ± 0.788 | [-1.166, +0.792] | +0.00014 ± 0.02045 | [-0.02526, +0.02553] |
| ECG | SA-MT / MT | Validation | 5 | +0.143 ± 0.403 | [-0.358, +0.644] | +0.00344 ± 0.01155 | [-0.01091, +0.01779] |
| ECG | SA-MT / MT | Test | 5 | +0.268 ± 0.548 | [-0.412, +0.948] | +0.01036 ± 0.00995 | [-0.00199, +0.02272] |
| ECG | LT-DTH / DTH | Validation | 5 | +0.262 ± 0.286 | [-0.093, +0.617] | +0.00728 ± 0.01401 | [-0.01012, +0.02467] |
| ECG | LT-DTH / DTH | Test | 5 | -0.017 ± 0.710 | [-0.899, +0.865] | +0.00189 ± 0.01690 | [-0.01908, +0.02287] |

## 6 Spike Activity and Computational Cost

Table 6 gives total and trainable parameters together with hidden spike activity. The spike count is per stored test sequence, including burn-in and saved minimum-length padding. Layer firing percentages count spikes relative to the available neuron-timestep positions over those stored lengths. The readout is nonspiking. Parameter counts are constant across the five seeds of each dataset–model group.

**Table 6.** Model parameters and hidden spike activity. Activity entries are mean ± sample SD across the five seeds.

| Dataset | Model | n | Parameters | Trainable parameters | Hidden spikes / sequence | L1 firing (%) | L2 firing (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 5 | 450,760 | 450,020 | 10,505.6 ± 552.2 | 9.57 ± 0.62 | 2.09 ± 0.12 |
| SHD* | MT | 5 | 452,200 | 451,460 | 10,753.8 ± 482.1 | 9.53 ± 0.54 | 2.41 ± 0.33 |
| SHD* | DTH | 5 | 451,484 | 450,744 | 10,441.2 ± 487.3 | 9.38 ± 0.40 | 2.21 ± 0.47 |
| SHD* | AMT | 5 | 452,920 | 452,180 | 10,794.5 ± 281.6 | 9.59 ± 0.08 | 2.39 ± 0.38 |
| SHD* | MT-TC | 5 | 452,200 | 451,460 | 10,846.3 ± 630.7 | 9.70 ± 0.78 | 2.34 ± 0.27 |
| SHD* | SA-MT | 5 | 452,920 | 452,180 | 10,966.4 ± 592.2 | 9.59 ± 0.53 | 2.58 ± 0.39 |
| SHD* | LT-DTH | 5 | 451,488 | 450,748 | 10,495.4 ± 524.8 | 9.63 ± 0.57 | 2.02 ± 0.13 |
| SSC | SE-adLIF | 5 | 1,689,910 | 1,688,435 | 45,235.9 ± 1,183.0 | 8.77 ± 0.26 | 12.18 ± 0.36 |
| SSC | MT | 5 | 1,692,790 | 1,691,315 | 48,239.7 ± 2,110.2 | 9.69 ± 0.64 | 12.65 ± 0.44 |
| SSC | DTH | 5 | 1,691,354 | 1,689,879 | 45,045.1 ± 2,982.4 | 8.79 ± 0.82 | 12.06 ± 0.60 |
| SSC | AMT | 5 | 1,694,230 | 1,692,755 | 49,187.2 ± 1,901.3 | 10.04 ± 0.67 | 12.73 ± 0.29 |
| SSC | MT-TC | 5 | 1,692,790 | 1,691,315 | 48,556.1 ± 1,534.7 | 9.83 ± 0.51 | 12.65 ± 0.43 |
| SSC | SA-MT | 5 | 1,694,230 | 1,692,755 | 49,151.1 ± 1,468.4 | 10.17 ± 0.75 | 12.58 ± 0.16 |
| SSC | LT-DTH | 5 | 1,691,358 | 1,689,883 | 44,409.7 ± 1,733.2 | 8.86 ± 0.56 | 11.70 ± 0.41 |
| ECG | SE-adLIF | 5 | 4,692 | 4,614 | 26,709.7 ± 1,168.0 | 21.43 ± 2.11 | 35.59 ± 1.63 |
| ECG | MT | 5 | 4,836 | 4,758 | 26,099.1 ± 824.1 | 20.85 ± 1.92 | 34.87 ± 2.10 |
| ECG | DTH | 5 | 4,768 | 4,690 | 29,321.1 ± 2,815.5 | 24.40 ± 3.23 | 38.20 ± 3.37 |
| ECG | AMT | 5 | 4,908 | 4,830 | 26,733.6 ± 1,172.5 | 21.96 ± 1.45 | 35.12 ± 1.38 |
| ECG | MT-TC | 5 | 4,836 | 4,758 | 27,342.9 ± 1,630.6 | 23.26 ± 2.69 | 35.12 ± 1.22 |
| ECG | SA-MT | 5 | 4,908 | 4,830 | 26,875.7 ± 1,078.1 | 22.10 ± 1.87 | 35.28 ± 1.64 |
| ECG | LT-DTH | 5 | 4,772 | 4,694 | 30,108.7 ± 1,379.4 | 25.70 ± 3.70 | 38.59 ± 1.75 |

AMT and SA-MT each add 720, 1,440, and 72 parameters relative to MT on SHD*, SSC, and ECG. LT-DTH adds four parameters relative to DTH, and MT-TC has the same parameter count as MT. Mean hidden spike counts are higher for the extension in eleven of the twelve direct-parent comparisons. In SSC, LT-DTH averages 635.5 fewer hidden spikes per sequence than DTH, with a paired sample SD of 3,969.0 spikes. [Paired activity differences](five-seed-results.md#matched-spike-activity-differences)

Table 7 distinguishes spike-driven operation estimates from executed dense matrix work and recorded time. SynOps estimate event-driven fan-out on the stored sequence extent. The saved ECG convention excludes the analog input projection from SynOps and accounts for it as dense matrix work. Dense GFLOPs count matrix work over batch-padded execution. Arithmetic GFLOPs add the recorded arithmetic scalar-operation counts. Nonlinearities and comparisons are represented separately in the underlying logical-operation totals. The timing measure is synchronized forward wall time per input sequence under the recorded sessions.

**Table 7.** Estimated operations and saved forward time across five seeds. Entries are mean ± sample SD. A displayed SD of zero denotes zero at the displayed precision.

| Dataset | Model | n | SynOps / sequence (millions) | Dense GFLOPs / sample | Arithmetic GFLOPs / sample | Forward ms / sample |
| --- | --- | --- | --- | --- | --- | --- |
| SHD* | SE-adLIF | 5 | 9.880 ± 0.397 | 0.24290 ± 0.00000 | 0.24782 ± 0.00000 | 1.263 ± 0.034 |
| SHD* | MT | 5 | 9.962 ± 0.329 | 0.24290 ± 0.00000 | 0.24901 ± 0.00000 | 1.822 ± 0.266 |
| SHD* | DTH | 5 | 9.799 ± 0.272 | 0.24290 ± 0.00000 | 0.25037 ± 0.00000 | 1.582 ± 0.048 |
| SHD* | AMT | 5 | 9.996 ± 0.092 | 0.24290 ± 0.00000 | 0.25077 ± 0.00000 | 1.852 ± 0.104 |
| SHD* | MT-TC | 5 | 10.049 ± 0.471 | 0.24290 ± 0.00000 | 0.24901 ± 0.00000 | 1.575 ± 0.089 |
| SHD* | SA-MT | 5 | 10.061 ± 0.368 | 0.24290 ± 0.00000 | 0.24979 ± 0.00000 | 1.637 ± 0.091 |
| SHD* | LT-DTH | 5 | 9.894 ± 0.371 | 0.24290 ± 0.00000 | 0.25037 ± 0.00000 | 1.794 ± 0.078 |
| SSC | SE-adLIF | 5 | 53.156 ± 1.230 | 1.00872 ± 0.00000 | 1.01958 ± 0.00000 | 1.409 ± 0.054 |
| SSC | MT | 5 | 56.769 ± 2.497 | 1.00872 ± 0.00000 | 1.02219 ± 0.00000 | 1.761 ± 0.135 |
| SSC | DTH | 5 | 53.048 ± 3.444 | 1.00872 ± 0.00000 | 1.02520 ± 0.00000 | 1.731 ± 0.116 |
| SSC | AMT | 5 | 58.001 ± 2.400 | 1.00872 ± 0.00000 | 1.02608 ± 0.00000 | 2.081 ± 0.211 |
| SSC | MT-TC | 5 | 57.218 ± 1.813 | 1.00872 ± 0.00000 | 1.02219 ± 0.00000 | 1.802 ± 0.107 |
| SSC | SA-MT | 5 | 58.175 ± 2.196 | 1.00872 ± 0.00000 | 1.02392 ± 0.00000 | 1.801 ± 0.085 |
| SSC | LT-DTH | 5 | 52.664 ± 2.070 | 1.00872 ± 0.00000 | 1.02520 ± 0.00000 | 2.046 ± 0.229 |
| ECG | SE-adLIF | 5 | 1.422 ± 0.074 | 0.01105 ± 0.00000 | 0.01345 ± 0.00000 | 31.497 ± 5.632 |
| ECG | MT | 5 | 1.388 ± 0.051 | 0.01105 ± 0.00000 | 0.01403 ± 0.00000 | 41.656 ± 4.144 |
| ECG | DTH | 5 | 1.574 ± 0.160 | 0.01105 ± 0.00000 | 0.01468 ± 0.00000 | 41.351 ± 3.517 |
| ECG | AMT | 5 | 1.431 ± 0.068 | 0.01105 ± 0.00000 | 0.01488 ± 0.00000 | 47.318 ± 2.012 |
| ECG | MT-TC | 5 | 1.475 ± 0.105 | 0.01105 ± 0.00000 | 0.01403 ± 0.00000 | 44.891 ± 2.022 |
| ECG | SA-MT | 5 | 1.439 ± 0.067 | 0.01105 ± 0.00000 | 0.01441 ± 0.00000 | 41.398 ± 1.614 |
| ECG | LT-DTH | 5 | 1.625 ± 0.107 | 0.01105 ± 0.00000 | 0.01468 ± 0.00000 | 44.458 ± 2.151 |

The SSC LT-DTH example separates activity and timing. It has lower mean hidden spike activity and SynOps than DTH, while its recorded mean forward time is 2.046 ms per sample compared with 1.731 ms for DTH. These recorded sessions include dense batch-padded work and differ in execution conditions, so we use the times descriptively. Spike counts and operation estimates quantify activity and computation. Energy would require direct measurement. [Measurement scopes](evidence-map.json)

## 7 Temporal Characteristics and Sensitivity Analysis

The diagnostics in this section use the three original training seeds. For recording $i$, let $B_i(x)=\mathrm{CE}_{P}(x)-\mathrm{CE}_{V}(x)$ for parent $P$ and variant $V$. For a transformation $T$, the paired effect is $B_i(Tx_i)-B_i(x_i)$. A positive value means the variant’s relative loss improved. The effect can be positive even when both models lose accuracy. Speech scaling and deletion use the saved speaker-clustered percentile intervals with their original multiplicity adjustments. Nominal per-interval coverage is 98.33% for three effects within each SHD* pair and 99.58% for twelve effects across SSC pairs, targeting 95% within each family. These intervals are conditional on the observed speakers and trained checkpoints. ECG results are descriptive across records and seeds. [Saved intervention values and interval families](../../../results/experiments/adaptation_stage8_synthesis_v1/INTERVENTIONS.csv)

### 7.1 Temporal scaling and event deletion

Scaling changes sequence duration, event rate, and the placement of events in time together. For ECG, nearest-bin-center resampling maps signed events, targets, and masks jointly, followed by reconstruction of the target-aligned blocks. This can change event counts and label proportions. In SHD*, the 0.9 scaling condition reduced the CE benefit of MT-TC relative to MT in all three seeds. In SSC, the 1.1 condition increased the CE benefit of LT-DTH relative to DTH in all three seeds. The saved intervals exclude zero for those two conditions and span zero for the other speech scaling comparisons. Table 8 gives the estimates for every scaling and deletion condition.

Event deletion preserves sequence length and targets while changing event density and local temporal statistics. Deleting 10% of SHD* events reduced the relative CE benefit of LT-DTH on average. Two of its three seed contrasts were negative. The remaining speech deletion intervals include zero. The ECG contrasts vary by seed, and their interpretation is limited to the observed sequences.

**Table 8.** Change in CE benefit after temporal scaling and 10% event deletion. Entries report the mean ± sample SD across three training seeds, followed by the saved speaker-clustered interval for speech. ECG entries are descriptive.

| Dataset | Extension / parent | Scale 0.9 | Scale 1.1 | Delete 10% |
| --- | --- | --- | --- | --- |
| SHD* | AMT / MT | −0.00873 ± 0.01145 [−0.03209, +0.00722] | +0.00211 ± 0.02837 [−0.02188, +0.02603] | +0.00148 ± 0.02225 [−0.00691, +0.01140] |
| SHD* | MT-TC / MT | −0.02303 ± 0.02323 [−0.04618, −0.00211] | +0.00906 ± 0.00945 [−0.00755, +0.02855] | +0.00822 ± 0.00854 [−0.00351, +0.02101] |
| SHD* | SA-MT / MT | −0.01193 ± 0.01218 [−0.03652, +0.00468] | +0.00050 ± 0.01483 [−0.02183, +0.01863] | +0.00234 ± 0.00647 [−0.00927, +0.01106] |
| SHD* | LT-DTH / DTH | −0.01136 ± 0.01847 [−0.03714, +0.01577] | −0.00212 ± 0.01788 [−0.01587, +0.01296] | −0.00578 ± 0.00750 [−0.01332, −0.00044] |
| SSC | AMT / MT | +0.00736 ± 0.01116 [−0.00249, +0.01673] | −0.00587 ± 0.02122 [−0.01733, +0.00577] | +0.00465 ± 0.00823 [−0.00339, +0.01226] |
| SSC | MT-TC / MT | +0.00580 ± 0.01803 [−0.00667, +0.01780] | −0.00681 ± 0.00776 [−0.01684, +0.00479] | −0.00138 ± 0.01169 [−0.00912, +0.00574] |
| SSC | SA-MT / MT | −0.00235 ± 0.01379 [−0.01350, +0.00916] | −0.00904 ± 0.00513 [−0.02083, +0.00216] | −0.00351 ± 0.01100 [−0.01181, +0.00479] |
| SSC | LT-DTH / DTH | −0.00882 ± 0.02059 [−0.02386, +0.00582] | +0.01409 ± 0.01651 [+0.00246, +0.02577] | −0.00236 ± 0.00884 [−0.01106, +0.00578] |
| ECG | AMT / MT | +0.00662 ± 0.02131 | +0.00236 ± 0.01206 | −0.00559 ± 0.01435 |
| ECG | MT-TC / MT | +0.00944 ± 0.01385 | −0.00315 ± 0.01678 | −0.00090 ± 0.02023 |
| ECG | SA-MT / MT | −0.00164 ± 0.02842 | −0.00642 ± 0.01625 | +0.00725 ± 0.00702 |
| ECG | LT-DTH / DTH | −0.00366 ± 0.03230 | +0.00432 ± 0.02108 | +0.00636 ± 0.01933 |

### 7.2 Window permutation

Speech window permutation reorders complete, nonoverlapping input windows of 5, 10, or 20 frames after the physical burn-in. It uses the same permutation across channels, preserves within-window order and per-channel event totals, and leaves incomplete trailing windows and synthetic padding in place. The three realizations at each width are averaged within seed. ECG is outside this speech permutation analysis because its time-varying labels require a separate target-alignment protocol.

Mean absolute validation accuracy fell for both models in all 24 dataset–pair–width groups. Larger windows preserved longer local segments and produced higher mean accuracy at the tested widths. Relative CE effects varied with the pair and width. For example, on SHD* the AMT–MT mean change in CE benefit was +2.081 at five frames and −0.457 at twenty frames. Figure 6A–B shows the absolute accuracy curves. [Finalized permutation results](../../../results/experiments/adaptation_temporal_permutation_finalized_v1/SUMMARY.json)

### 7.3 Input descriptors and surrogate sensitivity

The input characterization covers mean activity, fast/slow variability contrast, and an autocorrelation decay descriptor. The short and long windows use 20 and 200 ms for speech and 20 and 200 model steps for ECG. Descriptor support excludes synthetic padding. The SHD* and SSC association models adjust for class, speaker, duration, and activity. The complete-case counts are 1,631 for SHD* and 9,979 for SSC. The ECG associations describe 30 sequences.

Table 9 reports the adjusted associations of fast/slow variability and autocorrelation decay with paired CE benefit for all four pairs. On SHD*, the saved cohort intervals for autocorrelation are positive for AMT and SA-MT, while their coefficient signs vary across training seeds. The AMT fast/slow contrast and LT-DTH autocorrelation intervals include zero. The speech intervals are speaker-clustered and conditional on the cohorts. Nominal per-interval coverage is 97.5% for the two-feature family within each SHD* pair and 99.375% for the eight estimates across the four SSC pairs, targeting 95% within each family. ECG coefficients are descriptive.

Median input activity was 11,106.7 events/s for 1,631 SHD* recordings, 8,318.3 events/s for 9,981 SSC recordings, and 0.296 events per model step for 30 ECG sequences. Mean input activity was an adjustment variable where estimable. The saved analysis gives its distribution and the adjusted coefficients for the other two descriptors. Two censored SSC autocorrelation observations were excluded from the joint fits. [Feature distributions and interval definitions](contribution-4-evidence.md)

**Table 9.** Adjusted associations with parent-minus-variant supervised CE. Coefficients are per original-cohort standard deviation of the descriptor. The three seed coefficients are ordered 42, 123, 456. The last column indicates whether all three coefficients share a sign. A dash denotes an unavailable interval.

| Dataset | Extension / parent | Descriptor | Valid n | Seed coefficients | Mean ± sample SD | Saved interval | Same sign |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SHD* | AMT / MT | Fast/slow contrast | 1,631 | −0.00749 / −0.04611 / +0.06789 | +0.00476 ± 0.05798 | [−0.02662, +0.05440] | No |
| SHD* | AMT / MT | Autocorrelation (ms) | 1,631 | −0.02379 / +0.09233 / +0.01177 | +0.02677 ± 0.05949 | [+0.00304, +0.06377] | No |
| SHD* | MT-TC / MT | Fast/slow contrast | 1,631 | +0.02204 / +0.01049 / +0.00477 | +0.01243 ± 0.00880 | [−0.05693, +0.07856] | Yes |
| SHD* | MT-TC / MT | Autocorrelation (ms) | 1,631 | +0.05570 / +0.08215 / −0.04659 | +0.03042 ± 0.06799 | [−0.00886, +0.11190] | No |
| SHD* | SA-MT / MT | Fast/slow contrast | 1,631 | −0.03590 / −0.03308 / +0.00999 | −0.01966 ± 0.02572 | [−0.04762, +0.00122] | No |
| SHD* | SA-MT / MT | Autocorrelation (ms) | 1,631 | +0.09686 / +0.03909 / −0.03894 | +0.03234 ± 0.06815 | [+0.00539, +0.07885] | No |
| SHD* | LT-DTH / DTH | Fast/slow contrast | 1,631 | −0.02390 / −0.00897 / +0.00277 | −0.01003 ± 0.01336 | [−0.06178, +0.02417] | No |
| SHD* | LT-DTH / DTH | Autocorrelation (ms) | 1,631 | −0.06648 / +0.03137 / −0.00698 | −0.01403 ± 0.04931 | [−0.05394, +0.00890] | No |
| SSC | AMT / MT | Fast/slow contrast | 9,979 | +0.02449 / −0.00719 / +0.01820 | +0.01183 ± 0.01677 | [−0.02266, +0.04472] | No |
| SSC | AMT / MT | Autocorrelation (ms) | 9,979 | −0.01515 / +0.02215 / −0.00891 | −0.00064 ± 0.01998 | [−0.02801, +0.02709] | No |
| SSC | MT-TC / MT | Fast/slow contrast | 9,979 | +0.00378 / −0.00046 / +0.04199 | +0.01510 ± 0.02338 | [−0.02336, +0.05030] | No |
| SSC | MT-TC / MT | Autocorrelation (ms) | 9,979 | +0.00450 / −0.00583 / −0.01333 | −0.00488 ± 0.00895 | [−0.02962, +0.02110] | No |
| SSC | SA-MT / MT | Fast/slow contrast | 9,979 | −0.00334 / −0.01113 / +0.01643 | +0.00065 ± 0.01421 | [−0.03225, +0.03470] | No |
| SSC | SA-MT / MT | Autocorrelation (ms) | 9,979 | +0.02111 / +0.04558 / +0.00813 | +0.02494 ± 0.01901 | [−0.00281, +0.05244] | Yes |
| SSC | LT-DTH / DTH | Fast/slow contrast | 9,979 | −0.01021 / −0.00861 / −0.00882 | −0.00921 ± 0.00087 | [−0.04821, +0.03079] | Yes |
| SSC | LT-DTH / DTH | Autocorrelation (ms) | 9,979 | +0.02620 / −0.01775 / −0.02701 | −0.00619 ± 0.02842 | [−0.03250, +0.01661] | No |
| ECG | AMT / MT | Fast/slow contrast | 30 | −0.00765 / −0.00559 / +0.05779 | +0.01485 ± 0.03720 | — | No |
| ECG | AMT / MT | Autocorrelation (steps) | 30 | +0.01788 / −0.00637 / −0.00434 | +0.00239 ± 0.01345 | — | No |
| ECG | MT-TC / MT | Fast/slow contrast | 30 | −0.07441 / −0.04824 / +0.00486 | −0.03926 ± 0.04039 | — | No |
| ECG | MT-TC / MT | Autocorrelation (steps) | 30 | +0.03095 / +0.01085 / +0.01438 | +0.01873 ± 0.01074 | — | Yes |
| ECG | SA-MT / MT | Fast/slow contrast | 30 | −0.04822 / +0.01990 / −0.04198 | −0.02343 ± 0.03766 | — | No |
| ECG | SA-MT / MT | Autocorrelation (steps) | 30 | +0.02125 / −0.01027 / +0.02516 | +0.01205 ± 0.01943 | — | No |
| ECG | LT-DTH / DTH | Fast/slow contrast | 30 | −0.04114 / +0.02122 / −0.07757 | −0.03250 ± 0.04996 | — | No |
| ECG | LT-DTH / DTH | Autocorrelation (steps) | 30 | −0.01087 / +0.01588 / −0.01192 | −0.00230 ± 0.01576 | — | No |

The input-gradient profiles use 40 SHD*, 70 SSC, and 30 ECG validation sequences per checkpoint, with weights frozen and the saved supervised CE differentiated with respect to the input. The profiles represent derivatives under the SLAYER surrogate, whose smooth derivative is used in the backward pass of the hard-spike model. They support interpretation as surrogate sensitivity. Physical-input sensitivity includes burn-in, with padding gradients reported separately. [Verified gradient scope](../../../results/experiments/adaptation_stage7_suite_v1/POST_RUN_REVIEW.md)

### 7.4 Constrained diagnostic inputs

The six-step optimization uses four fixed recordings per checkpoint and relocates up to 1% of native events within channels. It preserves sequence length, targets, masks, and per-channel event totals, preserving the two ECG polarities separately. The parent and variant receive the same input. Three random controls match the actual movement allocation. We retain all 216 attempts, including the 171 with an accepted nonzero change.

Figure 6C shows the optimized-minus-random change in parent-minus-variant supervised CE. The mean is positive in 11 of 12 dataset–pair cells when the parent selects the inputs and negative in all 12 when the variant selects them. The contrast therefore depends on which model selects the diagnostic input. Both origins and the random controls characterize sensitivity on the registered records and budget. [Saved contrasts by origin](../../../results/experiments/adaptation_stage8_synthesis_v1/DIAGNOSTIC_ORIGINS.csv) · [Verified optimization scope](../../../results/experiments/adaptation_stage7_suite_v1/POST_RUN_REVIEW.md)

![Speech permutation accuracy by window width and optimized-minus-random CE contrasts for each selection origin.](../v02/figures/08-temporal-sensitivity.png)

**Figure 6.** Panels A and B show mean absolute validation accuracy under speech window permutation. Dashed lines show parents and solid lines show variants. Panel C gives optimized-minus-random changes in relative CE for both selection origins. Error bars show sample SD across three training seeds. Panel C uses dataset-specific CE units and a separate diagnostic cohort.

## 8 Discussion

### 8.1 What each extension changes

The four comparisons examine distinct ways of changing a common adaptive model. AMT changes how recent layer activity weights the two MT adaptation currents. On SHD*, its test-accuracy contrast changes sign between the original and added seed cohorts. This sensitivity to training seeds makes the aggregate gap alone a poor description of its behavior. SA-MT releases the shared spike-feedback coefficient. Its consistent SSC validation accuracy decrease and favorable mean ECG test scores illustrate the dependence of the measured outcome on the task and split.

MT-TC tests a change to the training loss with the same inference architecture and parameter count as MT. In SSC, accuracy improves in each of the five ordinary test pairs, while CE improves in two. Accuracy counts whether the top class is correct. CE also depends on the scores assigned to the true class and its alternatives. The separate diagnostics use nonoverlapping output windows. At all three SSC widths, adjacent-window JS and mean-membrane window CE are lower for MT-TC in seeds 42 and 123 and higher in seed 456. LT-DTH has favorable mean validation CE differences across all three datasets, while its ordinary test accuracy contrast varies in direction. Its learned parameters operate at the layer level, and the saved input associations remain conditional on the measured recordings and checkpoints. [Matched differences and seed rows](five-seed-results.md#matched-performance-differences) · [SSC output-window evidence](../../../results/experiments/adaptation_ssc_windows_v1/SUMMARY.md)

### 8.2 Performance, activity, and cost

The shared SE-adLIF reference provides context for the direct-parent comparisons. DTH has the highest observed ordinary test accuracy on SHD*. The reference and MT-TC are tied at the displayed precision on SSC, while SA-MT has the highest observed mean on ECG. Comparing extensions directly with their parents shows that nominal paired test intervals span zero throughout. The test rankings describe the evaluated settings, and the paired results show the variability behind them.

Parameter counts, spikes, operation estimates, and recorded forward time capture different consequences of each design. The SSC LT-DTH example shows how lower stored-sequence spike activity and SynOps can accompany longer recorded forward time. Timing spans measurement sessions and includes executing the dense model over padded batches. A controlled timing comparison would require a shared measurement session and controlled execution conditions. Energy in joules is outside the measured outcomes. [Five-seed results and measurement scopes](five-seed-results.md)

### 8.3 What the temporal diagnostics show

The large accuracy decrease after speech window permutation supports the importance of preserving temporal order at the tested scales. The relative loss effects in scaling and deletion apply to the particular transformations, which change several input properties jointly. The mixed seed signs in some input-feature associations limit their use as predictors of relative model performance. The strong dependence on optimization origin shows that controlled input changes can expose model-specific sensitivity under the registered objective and budget. These results characterize the observed inputs and models. Causal feature mediation would require a separate design.

### 8.4 Limits of the comparison

Checkpoint selection uses the fixed validation partitions, and earlier ordinary test scores were available during development. The five matched seeds improve the description of training variability on these splits. The nominal paired intervals are unadjusted, and independent confirmation would require a new evaluation protocol with unseen data. The ECG subset and splits are sequence-level, and verified patient identities and a physical conversion for the derived time axis are unavailable. The secondary diagnostics retain their three-seed cohorts. Their intervals describe the registered interventions, while the five-seed intervals describe variation between paired training runs.

## 9 Conclusion

We evaluated activity-dependent current mixing, temporal consistency regularization, independent branch spike feedback, and learnable activity-trace decays within a common SE-adLIF framework. Five matched training seeds supported comparisons with each extension’s direct parent and the SE-adLIF reference across three benchmarks. The observed performance differences varied with the task and metric, and the paired test intervals included zero. Hidden spike activity, estimated operations, and recorded forward time captured different aspects of computational behavior. Exploratory diagnostics showed that speech classification was sensitive to window permutation and that relative responses to optimized inputs depended on the selecting model. The combined evidence identifies where specific changes to adaptation affect the saved models and where evaluation on independent data would be needed to establish broader effects.

## References

- Baronig, M., Ferrand, R., Sabathiel, S., and Legenstein, R. (2025). [Advancing spatio-temporal processing through adaptation in spiking neural networks](https://www.nature.com/articles/s41467-025-60878-z). *Nature Communications*, 16, 5776. DOI 10.1038/s41467-025-60878-z.
- Bellec, G., Salaj, D., Subramoney, A., Legenstein, R., and Maass, W. (2018). [Long short-term memory and learning-to-learn in networks of spiking neurons](https://papers.neurips.cc/paper_files/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html). *Advances in Neural Information Processing Systems*, 31.
- Bittar, A., and Garner, P. N. (2022). [A surrogate gradient spiking baseline for speech command recognition](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.865897/full). *Frontiers in Neuroscience*, 16, 865897. DOI 10.3389/fnins.2022.865897.
- Cramer, B., Stradmann, Y., Schemmel, J., and Zenke, F. (2022). [The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks](https://arxiv.org/abs/1910.07407). *IEEE Transactions on Neural Networks and Learning Systems*, 33(7), 2744–2757.
- Deep, D., Tiwari, A., and Chauhan, A. (2026). [Local Timescale Gates for Timescale-Robust Continual Spiking Neural Networks](https://arxiv.org/abs/2510.12843v2). arXiv:2510.12843v2, revised 8 October 2026.
- Deng, S., Li, Y., Zhang, S., and Gu, S. (2022). [Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting](https://arxiv.org/abs/2202.11946). *International Conference on Learning Representations*.
- Laguna, P., Mark, R. G., Goldberger, A. L., and Moody, G. B. (1997). [A database for evaluation of algorithms for measurement of QT and other waveform intervals in the ECG](https://physionet.org/content/qtdb/1.0.0/eval/). *Computers in Cardiology*, 24, 673–676.
- Mihalaş, Ş., and Niebur, E. (2009). [A Generalized Linear Integrate-and-Fire Neural Model Produces Diverse Spiking Behaviors](https://pubmed.ncbi.nlm.nih.gov/18928368/). *Neural Computation*, 21(3), 704–718. DOI 10.1162/neco.2008.12-07-680.
- Shaban, A., Bezugam, S. S., and Suri, M. (2021). [An adaptive threshold neuron for recurrent spiking neural networks with nanodevice hardware implementation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8270926/). *Nature Communications*, 12, 4234. DOI 10.1038/s41467-021-24427-8.
- Shrestha, S. B., and Orchard, G. (2018). [SLAYER: Spike Layer Error Reassignment in Time](https://proceedings.neurips.cc/paper_files/paper/2018/hash/82f2b308c3b01637c607ce05f52a2fed-Abstract.html). *Advances in Neural Information Processing Systems*, 31.
- Sun, K., Duan, P., Huang, Y., Zhang, G., Smith, B., Gong, N., and Kuhlmann, L. (2026). [Not All Timesteps Matter Equally: Selective Alignment Knowledge Distillation for Spiking Neural Networks](https://ijcai.org/proceedings/2026/410). *International Joint Conference on Artificial Intelligence*, 3682–3690. DOI 10.24963/ijcai.2026/410.
- Teeter, C., Iyer, R., Menon, V., Gouwens, N., Feng, D., Berg, J., Szafer, A., Cain, N., Zeng, H., Hawrylycz, M., Koch, C., and Mihalas, S. (2018). [Generalized leaky integrate-and-fire models classify multiple neuron types](https://pmc.ncbi.nlm.nih.gov/articles/PMC5818568/). *Nature Communications*, 9, 709. DOI 10.1038/s41467-017-02717-4.
- Yan, J., Wang, C., Ma, D., Tang, H., Zheng, Q., and Pan, G. (2025). [Training High Performance Spiking Neural Network by Temporal Model Calibration](https://proceedings.mlr.press/v267/yan25c.html). *Proceedings of Machine Learning Research*, 267, 70289–70308.
- Yin, B., Corradi, F., and Bohté, S. M. (2021). [Accurate and efficient time-domain classification with adaptive spiking recurrent neural networks](https://www.nature.com/articles/s42256-021-00397-w). *Nature Machine Intelligence*, 3, 905–913. DOI 10.1038/s42256-021-00397-w.
- Yu, K., Yu, C., Zhang, T., Zhao, X., Yang, S., Wang, H., Zhang, Q., and Xu, Q. (2025). [Temporal Separation with Entropy Regularization for Knowledge Distillation in Spiking Neural Networks](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_Temporal_Separation_with_Entropy_Regularization_for_Knowledge_Distillation_in_Spiking_CVPR_2025_paper.pdf). *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 8806–8816.
- Zuo, L., Ding, Y., Jing, M., Yang, K., and Deng, H. (2026). [Learning spatio-temporal consistency in spiking neural networks by self-distillation](https://www.sciencedirect.com/science/article/pii/S0031320326000713). *Pattern Recognition*, 175, 113108. DOI 10.1016/j.patcog.2026.113108.
