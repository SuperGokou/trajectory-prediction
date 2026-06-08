# Project 06: Behavior & Trajectory Prediction

> 🌐 English | [中文 / Chinese](README.zh.md)

> Module: Prediction & Decision-Making | Priority: P0 (mandatory link in the L2++ → L4 core pipeline) | Upstream/downstream dependencies: upstream [01 BEV Visual Perception / 02 Multi-Sensor Fusion Perception / 03 Occupancy Network] and [04 HD Map / 05 High-Precision Localization]; downstream [07 Interactive Decision-Making & Behavior Planning / 08 Trajectory Planning & Drive-by-Wire Control]; supports [09 End-to-End & World Model]; data supplied by [11 Data Closed Loop / 12 Auto-Labeling]; validation depends on [13 Simulation Test Platform] | Owning team: Prediction & Forecasting Group | Target mass-production/deployment timeline: 2026 Q4 urban NOA mass-production rollout, 2027 Q3 supporting L4 Robotaxi pilot operation

---

## 1. Project Overview & Value

### 1.1 Project Positioning

Behavior & trajectory prediction (hereinafter "prediction") is the core hub that connects "perceiving the present" with "deciding the future." Its mission is: based on the dynamic/static environment representation output by perception and HD map priors, to produce probabilistic predictions of the **intent** and **multimodal trajectories** of all traffic participants around the ego vehicle (motor vehicles, pedestrians, two-wheelers/non-motorized vehicles, animals, and unknown movable obstacles) over the next 1–8 seconds, and to output an uncertainty-aware "future world" for downstream decision-making and planning to consume.

The prediction module is the key capability leap "from seeing to anticipating" in the evolution from L2++ to L4. Without reliable prediction, decision-making can only perform passive emergency avoidance (reactive), and cannot achieve human-like, forward-looking, game-theoretic proactive decision-making.

### 1.2 Core Value

| Value Dimension | Description | Quantified Benefit (vs. baseline without forward-looking prediction) |
|---|---|---|
| Safety | Anticipate cut-in, jaywalking, and hard-braking propagation in advance | Urban AEB false-trigger rate ↓ 40%, passive takeovers (caused by prediction errors) ↓ 35% |
| Comfort | Forward-looking deceleration replaces hard braking; smooth lane changes and merges | Longitudinal jerk P95 ↓ 30%, passenger motion-sickness complaints ↓ 50% |
| Traffic Efficiency | Anticipate lead-vehicle intent, reducing unnecessary yielding/hard stops | Urban average speed ↑ 8–12%, ineffective brake-to-stop events ↓ 25% |
| Human-Likeness | Provide the "opponent intent" priors required for game-theoretic interaction | Miles Per Intervention (MPI) target raised to ≥ 200 km (urban) |
| Data Closed Loop | Prediction residuals (predicted vs. actual) are a high-value mining signal | Long-tail scenario mining hit rate ↑ (prediction error as an active-learning trigger) |

### 1.3 Scope Boundaries

- **In Scope**: multi-agent intent classification, multimodal trajectory regression, scene-level joint prediction, map constraints, uncertainty/probabilistic output, interaction modeling, and integration with occupancy prediction within the drivable area.
- **Out of Scope**: the decision-making game itself (see 07), ego-vehicle trajectory planning (see 08), object detection and tracking themselves (see 01/02/03; this project consumes their tracklet output).

---

## 2. Technical Background & Status (Technology-Route Comparison + Selection Rationale)

### 2.1 Evolution of Industry Technology

1. **Physical/kinematic model era** (CV/CA/CTRV + Kalman): extrapolation based solely on constant velocity/constant acceleration/constant turn rate, with no interaction, no map, and no intent; diverges beyond 3 s.
2. **Machine learning + rasterization era**: render the scene as a BEV multi-channel image and regress trajectories with a CNN (e.g., MultiPath, ChauffeurNet). High representation loss and high compute.
3. **Vectorization era**: VectorNet represents the map and trajectories as polyline subgraphs + a global interaction graph—lossless information, low compute—becoming mainstream.
4. **Transformer attention era**: LaneGCN, mmTransformer, Wayformer, MTR (Motion Transformer), QCNet, etc., model agent-agent / agent-map interactions with attention, using learnable queries/anchors for multimodality.
5. **Joint/scene-level prediction**: from marginal (each agent independent) to joint (scene-consistent) prediction—SceneTransformer / M2I—resolving mutually contradictory multi-vehicle predictions.
6. **Prediction-planning fusion / end-to-end**: UniAD, VAD embed prediction in a differentiable pipeline, converging with the 09 world-model route.

### 2.2 Technology-Route Comparison Table

| Dimension | Physical Model (CV/CTRV) | Rasterized CNN | Vectorized VectorNet | Transformer (MTR/Wayformer) | End-to-End Joint (UniAD/VAD) |
|---|---|---|---|---|---|
| Scene representation | State vector | BEV multi-channel image | Polyline vector subgraph | Polyline + attention tokens | Implicit BEV features |
| Interaction modeling | None | Implicit (receptive field) | Global interaction graph (GNN) | Explicit attention | End-to-end implicit |
| Multimodality | Not supported | Multiple heads | Anchor/clustering | Learnable query (K=6) | Query |
| Map constraints | None | Rendered into image | Vectorized lane topology | Lane tokens + intention points | Implicit BEV |
| minADE@6s (Argoverse2 scale) | >3.0 m | ~1.2 m | ~0.85 m | ~0.62 m | ~0.6 m (joint) |
| Inference latency (Orin, single frame) | <1 ms | 40–80 ms | 12–20 ms | 15–30 ms | 40–70 ms (full stack) |
| Interpretability | High | Low | Medium | Medium (attention visualization) | Low |
| Engineering controllability/degradability | High | Medium | High | High | Low |
| Data requirement | Extremely low | High | Medium | Medium-high | Extremely high |

### 2.3 Selection Decision

**Main route: vectorized scene representation (VectorNet approach) + Transformer multimodal decoding (MTR/Wayformer approach) + explicit map constraints + scene-level consistency head.**

Selection rationale:
1. **Optimal accuracy-compute balance**: on a single Orin SoC, it can achieve minADE@6s ≤ 0.5 m with end-to-end latency ≤ 30 ms, meeting mass-production real-time requirements.
2. **Interpretable + degradable**: compared with the end-to-end black box, vectorization + attention provides visualizable attention weights and intent-classification intermediate products, facilitating SOTIF argumentation and functional-safety degradation.
3. **Not mutually exclusive with the 09 route**: this module outputs a standardized "future world" interface that serves both explicit decision-making (07) and can act as a supervisory signal and reference baseline (shadow evaluation) for the end-to-end world model (09).
4. **Physical model as a safety fallback**: retain CTRV/IMM as the fallback predictor when the model fails (see Chapter 11).

---

## 3. System Architecture (Module Decomposition, Data Flow, ASCII Diagram)

### 3.1 Module Decomposition

| Submodule | Responsibility | Key Output |
|---|---|---|
| M1 Scene context construction | Fuse tracklets, lane topology, traffic lights, and occupancy grid; unify into the ego-vehicle coordinate frame | Vectorized scene graph |
| M2 Vector encoder | Polyline subgraph encoding (agent history, lanes, crosswalks, stop lines) | Node/edge feature embeddings |
| M3 Interaction encoder | Agent-Agent / Agent-Map / Agent-Light attention | Context-aggregated features |
| M4 Intent classification head | Discrete intent (go straight/turn left/turn right/lane change/yield/cross/stop) | Intent probability distribution |
| M5 Multimodal trajectory decoding | K=6 modal trajectories per agent + confidence + covariance | Multimodal trajectory set |
| M6 Scene consistency head | Resolve conflicts across modes, output joint-consistent scene | Scene-level joint trajectories |
| M7 Uncertainty estimation | Aleatoric uncertainty (covariance) + epistemic uncertainty (OOD score) | Σ(t), OOD flag |
| M8 Safety fallback predictor | IMM (CV/CA/CTRV) physical extrapolation | Fallback trajectory |
| M9 Post-processing & interface | Map-boundary clipping, drivable-area constraints, protocol packaging | Standard prediction message |

### 3.2 Data Flow ASCII Diagram

```
        ┌──────────────────────── Upstream Input ────────────────────────┐
        │ 01 BEV Perception  02 Fusion Perception  03 Occupancy Net  04 HD Map  05 Localization │
        │ Dynamic-object tracklet/velocity/heading  General-obstacle occupancy  Lane topology/traffic lights  Ego pose │
        └───────┬──────────────┬───────────┬───────────┬──────────┘
                │              │           │           │
                ▼              ▼           ▼           ▼
        ┌───────────────────────────────────────────────────────┐
        │  M1 Scene Context Construction (spatiotemporal align / coord unify / 2s history cache) │
        └───────────────────────┬───────────────────────────────┘
                                │ Vectorized scene graph (agent polylines + map polylines)
                                ▼
        ┌───────────────┐   ┌───────────────────────────────────┐
        │ M2 Vector Enc. │──▶│ M3 Interaction Encoder (multi-head attention) │
        │ Polyline Subnet│   │ A-A / A-Map / A-Light Cross-Attn   │
        └───────────────┘   └──────┬────────────────────┬────────┘
                                    │                    │
                          ┌─────────▼──────┐   ┌─────────▼──────────┐
                          │ M4 Intent Head │   │ M5 Multimodal Traj Dec. │
                          │ (8-class intent prob) │   │ K=6 modes+conf+covariance │
                          └─────────┬──────┘   └─────────┬──────────┘
                                    └──────────┬─────────┘
                                               ▼
                                  ┌──────────────────────────┐
                                  │ M6 Scene Consistency Head (joint) │
                                  └─────────────┬────────────┘
                                                ▼
                       ┌──────────────────────────────────────────┐
                       │ M7 Uncertainty Estimation (Σ / OOD)        │
                       │ M8 IMM Fallback Predictor (parallel bypass) │
                       └─────────────────┬────────────────────────┘
                                         ▼
                       ┌──────────────────────────────────────────┐
                       │ M9 Post-processing (map clip/drivable constraint/protocol pack) │
                       └─────────────────┬────────────────────────┘
                                         ▼
        ┌──────────────────────── Downstream Output ────────────────────────┐
        │ 07 Interactive Decision-Making (intent + multimodal trajectory + probability) │
        │ 08 Trajectory Planning (occupancy prediction / spatiotemporal corridor) │
        │ 11 Data Closed Loop (prediction-residual mining)  13 Simulation (replay evaluation) │
        └──────────────────────────────────────────────────────────┘
```

### 3.3 Input/Output Definitions

**Input (standardized interface, protobuf/CDR over DDS):**

| Field | Type | Source | Description |
|---|---|---|---|
| agents[] | TrackedObject | 01/02 | id, class, pose, velocity, acceleration, history trajectory (2s@10Hz), tracking confidence |
| occupancy | OccGrid | 03 | General-obstacle occupancy grid (0.2 m resolution) |
| lanes[] | LaneGraph | 04 | Lane centerlines, connectivity, speed limit, turn attributes |
| crossings[] | Crosswalk/StopLine | 04 | Crosswalks, stop lines, yield lines |
| signals[] | TrafficLight | 01/04 | Traffic-light state and phase countdown |
| ego_pose | Pose6DoF | 05 | Ego-vehicle pose (UTM/local), covariance |

**Output:**

| Field | Type | Consumer | Description |
|---|---|---|---|
| predictions[] | AgentPrediction | 07/08 | Per agent: intent distribution, K=6 modal trajectories (8s@10Hz = 80 points), per-mode probability, per-point covariance Σ(t) |
| scene_joint | SceneFuture | 07 | Scene-level consistent top-M joint futures |
| uncertainty | UncMeta | 07/11 | OOD score, model confidence, whether fallback is triggered |
| health | ModuleHealth | 15/17 | Latency, dropped frames, degradation state |

---

## 4. Key Technologies & Algorithms

### 4.1 Vectorized Scene Representation (VectorNet Approach)

- Discretize each lane, crosswalk, and agent history trajectory into directed polyline segments, with per-segment attributes: start/end point coordinates, heading, type one-hot, timestamp.
- **Polyline Subgraph**: perform local maxpool aggregation over vectors within the same entity to obtain entity-level node features.
- **Global Interaction Graph**: apply fully connected attention over all entity nodes to model agent-agent and agent-map interactions.
- Advantages: lossless coordinates, translation/rotation normalizable (agent-centric normalization centered on the target agent), low compute, high accuracy.

### 4.2 Transformer Multimodal Decoding (MTR / Wayformer Approach)

- **Motion Query / Anchor**: preset K=6 learnable intent queries per agent (or anchors obtained by clustering the training-set trajectories); each query decodes one modal trajectory + confidence.
- **Cross-Attention**: queries cross-attend to scene-context tokens (agent + map + light), iteratively refining layer by layer (similar to multi-layer refine in a DETR decoder).
- **Dense Future + Intention Point**: drawing on MTR, use dense future prediction as auxiliary supervision + intention points (intent endpoints) for guidance, accelerating convergence and improving far-horizon accuracy.
- **Wayformer fusion strategy**: support early/late/hierarchical multimodal-input fusion; this project adopts hierarchical attention to balance compute and accuracy.

### 4.3 Interaction Modeling

- **Multi-relation attention**: separately model the three relation types A-A (game/car-following), A-Map (lane constraints), and A-Light (signal phase), using relation-aware positional encoding.
- **Social force + attention hybrid**: pedestrians/two-wheelers additionally introduce social-force priors as attention bias, improving the prediction stability of vulnerable road users (VRUs).

### 4.4 Map Constraints

- After decoding, project trajectories onto the lane topology, penalizing off-boundary/wrong-way/solid-line-crossing modes;
- For intersection scenarios, use lane connectivity to prune unreachable modes;
- The drivable area (from the 03 occupancy network) is applied as a hard-constraint mask.

### 4.5 Uncertainty Output

- **Aleatoric uncertainty**: decode per-point 2D Gaussian covariance Σ(t), trained with NLL (negative log-likelihood)/Laplace loss.
- **Epistemic uncertainty**: estimated via Deep Ensemble (N=3 submodels) or MC-Dropout; OOD detection uses a feature-space Mahalanobis-distance threshold.
- Output supplied to 07 for risk-aware decision-making and fallback triggering.

### 4.6 Scene-Level Consistency (Joint)

- Apply NMS + joint sampling over the marginal modes, selecting the top-M scene-consistent combinations to eliminate the deadlock contradiction of "A yields to B while B also yields to A."

### 4.7 Loss Functions

| Loss Term | Form | Weight |
|---|---|---|
| Regression (winner-take-all) | best-of-K Huber/NLL | 1.0 |
| Classification (mode confidence) | Cross-Entropy (soft target = nearest mode to GT) | 0.5 |
| Intent classification | Focal Loss (to handle class imbalance) | 0.3 |
| Map compliance | off-road / off-route penalty | 0.2 |
| Auxiliary dense future | dense L1 | 0.2 |

---

## 5. Functional Requirements & Technical Metrics (Quantified KPIs)

### 5.1 Accuracy Metrics

| Metric | Definition | Target (Urban) | Target (Highway) |
|---|---|---|---|
| minADE@6s | Average displacement error of the best of K=6 modes | ≤ 0.50 m | ≤ 0.40 m |
| minFDE@6s | Final displacement error of the best of K=6 modes | ≤ 1.10 m | ≤ 0.90 m |
| minADE@8s | Best 8-second average displacement error | ≤ 0.85 m | ≤ 0.70 m |
| Miss Rate@6s | Endpoint error > 2 m counts as a miss | ≤ 8% | ≤ 5% |
| MR (VRU) | Pedestrian/two-wheeler miss rate | ≤ 12% | — |
| Brier-minFDE | Probability-calibration joint metric | ≤ 1.50 | ≤ 1.30 |
| Intent classification F1 | 8-class macro-average F1 | ≥ 0.90 | ≥ 0.92 |
| cut-in lead time | Lead time for early recognition of cut-in intent | ≥ 1.5 s | ≥ 2.0 s |
| ECE | Expected Calibration Error (uncertainty) | ≤ 0.05 | ≤ 0.05 |

### 5.2 Performance Metrics (On-Vehicle Orin)

| Metric | Target |
|---|---|
| End-to-end prediction latency (P99) | ≤ 30 ms |
| Per-frame agent processing cap | ≥ 64 |
| Operating frequency | ≥ 10 Hz (synchronized with perception) |
| Model GPU memory footprint | ≤ 1.5 GB |
| INT8 quantization accuracy loss (minADE) | ≤ 3% |
| Number of modes K | 6 (configurable 1/3/6) |
| Prediction horizon | 8 s (0.1 s step, 80 points) |

### 5.3 Robustness Metrics

| Metric | Target |
|---|---|
| Prediction stability under tracking ID switches (trajectory jitter) | jitter < 0.2 m |
| Degradation availability under 1-frame perception miss | 100% trigger IMM fallback |
| OOD scenario recall | ≥ 85% |

---

## 6. Data Requirements & Data Flow

### 6.1 Data Requirements

| Data Type | Scale Target | Source |
|---|---|---|
| Ground-truth trajectory dataset (labeled) | ≥ 50 million agent-scene segments | 12 Auto-Labeling + manual QC |
| Long-tail scenario library | ≥ 500,000 entries (cut-in/cross/wrong-way/hard-brake propagation) | 11 Data Closed-Loop mining |
| Shadow-mode prediction residuals | Continuously accumulated, daily increase ≥ 2 million entries | 14 Shadow Mode |
| Simulated synthetic data | ≥ 10 million segments (rare interactions) | 13 Simulation Platform |
| Map priors | Full-coverage urban road topology | 04 HD Map |

### 6.2 Data Closed Loop

```
On-vehicle prediction residual (predicted vs. actual future) ──▶ 14 Shadow Mode upload ──▶ 11 DataEngine mining
        ▲                                                      │
        │                                                      ▼
    OTA model update ◀── 17 Safety Release ◀── 13 Simulation Regression ◀── Retraining ◀── 12 Auto-Labeling ground truth
```

- **Mining triggers**: prediction FDE > threshold, high mode-probability entropy, OOD flag, the 5 s window before a takeover event.
- **Data slicing**: slice and return ±10 s centered on the moment of prediction error.
- **Quality gate**: labeling consistency ≥ 95% (IoU/pose), time-synchronization error ≤ 10 ms.

---

## 7. Software & Hardware Dependencies

### 7.1 On-Vehicle

| Item | Specification |
|---|---|
| Compute platform | NVIDIA Orin-X (254 TOPS) / next-generation platform (see 10) |
| Inference framework | TensorRT 8.6+, INT8/FP16 mixed precision |
| Middleware | DDS (Cyclone/Fast-DDS), zero-copy shared memory |
| Memory budget | ≤ 1.5 GB GPU memory, ≤ 512 MB main memory (scene cache) |

### 7.2 Cloud/Training

| Item | Specification |
|---|---|
| Training cluster | ≥ 64× A100/H100, DDP + ZeRO |
| Framework | PyTorch 2.x + Lightning, export ONNX → TensorRT |
| Data lake | 11 DataEngine (object storage + feature store) |
| Simulation interface | 13 platform OpenSCENARIO/log-replay |

---

## 8. Development Plan & Milestones

| Phase | Time | Milestone | Key Deliverable |
|---|---|---|---|
| P0 Pre-research & selection | 2025 Q3 | Baseline reproduction, route determined | VectorNet+MTR baseline, minADE@6s ≤ 0.65 m |
| P1 Algorithm prototype | 2025 Q4 | Multimodal + intent + uncertainty integrated | Offline minADE@6s ≤ 0.55 m, intent F1 ≥ 0.85 |
| P2 On-vehicle deployment | 2026 Q1 | Orin real-time + quantization | P99 ≤ 35 ms, quantization loss ≤ 5% |
| P3 Joint debugging with decision-making | 2026 Q2 | Closed-loop joint debugging with 07/08 | Urban takeover MPI ≥ 120 km (internal beta) |
| P4 Data closed-loop iteration | 2026 Q3 | Long-tail mining + regression | minADE@6s ≤ 0.50 m, P99 ≤ 30 ms |
| P5 Mass-production release | 2026 Q4 | Urban NOA mass production | Pass 17 safety release, MPI ≥ 200 km |
| P6 L4 enhancement | 2027 Q1-Q3 | Scene-level joint + Robotaxi | Joint consistency, MR ≤ 5% |

---

## 9. Team Composition & Division of Labor

| Role | Headcount | Responsibility |
|---|---|---|
| Project lead/architect | 1 | Technology route, cross-module alignment, milestone control |
| Prediction algorithm engineer | 6 | Vector encoding / Transformer decoding / intent modeling |
| Interaction & game algorithm | 2 | A-A interaction, scene-level joint, social-force modeling |
| Uncertainty/SOTIF algorithm | 2 | Covariance / OOD / fallback logic |
| On-vehicle deployment engineer | 3 | TensorRT quantization, latency optimization, middleware |
| Data engineer | 3 | Dataset construction, mining triggers, feature store |
| Simulation validation engineer | 2 | Replay evaluation, metric system, regression |
| Test engineer | 2 | KPI acceptance, road-test integration |
| **Total** | **21** | — |

---

## 10. Testing & Validation Plan

### 10.1 Test Levels

| Level | Method | Tool/Platform | Pass Threshold |
|---|---|---|---|
| Unit/algorithm | Offline dataset evaluation | Internal + Argoverse2/nuScenes/WOMD | minADE/minFDE/MR meet targets |
| Integration | Interface joint debugging with 01-05 | HIL/SIL | 100% interface-contract pass |
| Closed-loop simulation | log-replay + synthetic scenarios | 13 Simulation Platform | Scenario library pass rate ≥ 98% |
| Shadow evaluation | On-vehicle shadow-mode residuals | 14 Shadow Mode | Residual distribution meets target, no regression |
| Real-vehicle road test | Urban/highway real roads | Test fleet | MPI and comfort meet targets |

### 10.2 Key Test Scenario Set

Cut-in/cut-out, unprotected left-turn oncoming-vehicle prediction, pedestrian jaywalking/sudden appearance (occluded), two-wheeler weaving, roundabout merge, hard-brake propagation, construction detour, traffic-light phase-change game.

---

## 11. Safety & Compliance (SOTIF / Degradation Strategy)

### 11.1 SOTIF (ISO 21448) Considerations

- **Functional-insufficiency identification**: OOD detection identifies out-of-distribution scenarios beyond the training distribution and flags low-confidence predictions;
- **Triggering-condition coverage**: maintain a list of "known unsafe (area 2)" scenarios and continuously validate via simulation;
- **Unknown-scenario mining**: continuously convert unknown-unsafe into known via shadow mode + data closed loop.

### 11.2 Multi-Level Degradation Strategy

| Degradation Level | Trigger Condition | Behavior |
|---|---|---|
| L0 Normal | Model healthy, latency on target | Output multimodal + joint |
| L1 Conservative | Some agents OOD / low confidence | Switch that agent to IMM physical prediction + enlarge covariance |
| L2 Fallback | Model timeout/crash/severe perception degradation | Full IMM (CV/CA/CTRV) extrapolation, notify 07 to enter conservative decision-making |
| L3 Safe stop | Fallback also untrustworthy | Report to 15/07, trigger MRC minimal-risk maneuver |

### 11.3 Compliance

- Data privacy: pedestrian trajectory anonymization, compliant with the Data Security Law / Personal Information Protection Law, stored within the country's borders (integrating with 16).
- Traceability: the prediction-decision pipeline is fully recordable and replayable (black box), meeting 17 release audit requirements.

---

## 12. Risks & Mitigations

| Risk | Level | Impact | Mitigation |
|---|---|---|---|
| Long-tail interaction prediction errors | High | Takeover/safety risk | Data closed-loop mining + joint prediction + IMM fallback |
| On-vehicle latency overrun | High | Real-time requirement not met | INT8 quantization, mode pruning, dynamic agent-count scheduling |
| Upstream perception jitter propagation | Medium | Prediction jitter | Temporal smoothing, tracking-consistency constraints |
| Probability calibration bias | Medium | Decision-risk misjudgment | Temperature scaling, ECE monitoring |
| Data labeling quality | Medium | Training ceiling limited | Auto-labeling QC + active learning |
| Conflict with the 09 end-to-end route | Low | Resource duplication | Unified interface, mutual reference/supervision |

---

## 13. Cost & Resource Budget

| Item | Budget (Annual) |
|---|---|
| Personnel (21 people) | ~ ¥38 million |
| Training compute (64-128 card cluster allocation) | ~ ¥15 million |
| Data labeling & collection (allocated with 12/14) | ~ ¥12 million |
| Simulation platform allocation (13) | ~ ¥6 million |
| On-vehicle software/hardware validation | ~ ¥4 million |
| **Total** | **~ ¥75 million** |

---

## 14. Deliverables

1. Prediction model (training code, ONNX/TensorRT engine, quantization scripts)
2. On-vehicle prediction middleware (DDS nodes, interface IDL)
3. Standardized prediction message protocol documentation (input/output contract)
4. Offline evaluation suite (KPI metric scripts + datasets)
5. Simulation scenario library and regression reports (integrating with 13)
6. SOTIF safety analysis report and degradation strategy documentation
7. Data closed-loop mining trigger configuration (integrating with 11)
8. Mass-production release test report (integrating with 17)

---

## 15. Acceptance Criteria

| Category | Acceptance Item | Standard |
|---|---|---|
| Accuracy | minADE@6s (urban) | ≤ 0.50 m |
| Accuracy | minFDE@6s (urban) | ≤ 1.10 m |
| Accuracy | Miss Rate@6s | ≤ 8% |
| Accuracy | Intent classification macro F1 | ≥ 0.90 |
| Accuracy | cut-in early recognition | ≥ 1.5 s |
| Calibration | ECE | ≤ 0.05 |
| Performance | End-to-end latency P99 | ≤ 30 ms |
| Performance | Operating frequency | ≥ 10 Hz |
| Performance | Quantization accuracy loss | ≤ 3% |
| Robustness | OOD recall | ≥ 85% |
| Robustness | Degradation 100% triggerable | Pass fault-injection test |
| Closed loop | Simulation scenario library pass rate | ≥ 98% |
| Real vehicle | Urban NOA MPI | ≥ 200 km |
| Safety | SOTIF report review | Pass 15/17 review |

> Only after all acceptance items meet targets and pass the review of [17 Test Validation & Safety Release System] may it enter OTA mass-production gray release.
