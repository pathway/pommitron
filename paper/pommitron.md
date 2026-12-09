# Pommitron: a partly model-based PPO agent for team Pommerman

Robin Ranjit Singh Chauhan, Pathway Intelligence Inc.

> **Authorship.** Robin Ranjit Singh Chauhan designed and wrote the Pommitron agent and all of its code himself, by hand, in 2018. No AI wrote any of the agent or its code.  
> Only this write-up was written by Claude (an AI assistant), in 2026, from the author's code and his December 2018 slides, and checked against the code.

Code: [github.com/pathway/pommerman-lab](https://github.com/pathway/pommerman-lab) (branch `freshy`); file references are to that branch. The submitted agent, its weights and its evaluation scores are in the author's private submission-image repository `pommitron-img-03` (21 November 2018). "Inferred" marks a claim that the code or the slides do not show directly.

## Abstract

Pommitron is a single-author entry in the NeurIPS 2018 Pommerman competition [1]. It is a PPO2 policy [2, 3] extended with three components. (1) **Futron**, a separate CNN that predicts where flames will be at several horizons, trained by supervised learning on frames the policy never sees, and fed to the policy as extra input channels. (2) **Cirriculotron**, a curriculum system in which each training regime fixes the opponents, the environment settings and a weighted reward string. (3) **Immortatron**, which saves game states from just before a loss and restarts training from them. The code holds further components at different stages: a persistent board memory and belief-state predictors (Rememberator), eight-fold board-symmetry augmentation, an action remapping and a rotation-equivariant policy head (Kaleidotron), a reward decomposed into about 18 named terms (Utilitron), and opponent pools that include the learner's own past policies (Opponitron). Opponents and the predictor run as ZeroMQ servers across many processes. Of about 100 submitted agents, 31 qualified for the tournament, and Pommitron ranked 20th of those 31. Through most of training no reward term penalised the agent's own death; the author added death penalties days before submission, too late to train the behaviour out fully.

## 1 Contributions

The agent combines the components below. Sections 3 to 6 describe each one.

| Component | Function | Status in the submission | Source |
|---|---|---|---|
| Slicetron | 20-layer board encoding with CoordConv [5], ability and time layers | used | `pommerman/obs_transformer.py:83-202` |
| Memtron: Pastron, Histron | 15-frame history; the policy sees the newest 2, Futron learns from the rest | used | `memtron.py:1007-1008, 1090-1110, 1190-1197` |
| Futron | Predicts flames at +1 step and over +3..+5 and +6..+12; 4 channels into the policy | used | `memtron.py:185-240, 373-725` |
| Centron | Re-centres every channel on the agent | used | `memtron.py:1300-1386` |
| Convolutron | Policy CNN; a second, rotation-equivariant head also built | simple head used | `stable_baselines_agent.py:143-292` |
| Rewarditron / Utilitron | Reward decomposed into about 18 named terms, mixed by a weighted string | used in training | `forward_model.py:18-36, 914-1128` |
| Cirriculotron, Envirotron | Training regimes of opponents, environment settings and reward | used in training | `CIRRIC_indiv.py` |
| Opponitron | Opponent pools: scripted agents, the learner's live weights, past policies over ZeroMQ | used in training | `CIRRIC_indiv.py:71-163`, `composite_agent.py:326-466` |
| Immortatron | Saves states before a loss and restarts training from them | used in runs; that agent not submitted | `envs/v0.py:239-277, 360-380` |
| Kaleidotron | Eight-fold symmetry augmentation; symmetric environment wrapper; action remap | augmentation used for Futron; wrapper off | `stats_help.py:70`, `kaleidoscope_env.py`, `agentlibs.py:22-40` |
| Rememberator | Persistent board memory; belief-state predictors | built, switched off | `memtron.py:241-284, 731-1004` |
| Maskitron | Masking of impossible actions (design); penalties for invalid actions | penalties in training | `stable_baselines_agent.py:225-239`, `forward_model.py:285-306` |
| Stimpytron | A harder scripted opponent | used in training | `pommerman/agents/stimpy_agent.py` |
| Compositron | Rule-based composition of agents | built, set to one policy | `composite_agent.py` |
| Ztron | ZeroMQ servers for agents and for Futron | used in training | `zmq_lib.py`, `agent_serve_multi.py`, `futron_serve_multi.py` |

## 2 The problem

Pommerman is a Bomberman-like game on an 11x11 board [1]. In the team game, two teams of two play; each agent sees only part of the board. A bomb explodes 10 ticks after it is placed, and flames spread by blast strength, so a safe move now depends on events several steps ahead. The game reward is only +1 or -1 at the end. The environment and the organisers' scripted opponent were slow, which the author lists as a constraint.

## 3 Agent design

```
 observation (dict)
      |
 Slicetron: 20 layers, 11x11
      |
 Memtron:  Histron stores 15 frames ---> Futron training memory
      |    Pastron outputs newest 2 frames (40 channels)
      |                 |
      |          Futron CNN (local or ZeroMQ server)
      |                 |  4 flame maps
      +--------+--------+
               |  44 channels
 Centron: re-centre on the agent, pad -0.05
               |
 Convolutron (PPO2 policy): 3 x conv3x3(32) -> FC1000 -> policy and value heads (64)
               |
          action (one of 6)
```

**Slicetron** turns the observation into 20 planes: fog, self, enemy, ally, wood, rigid wall, two power-up planes, flames, bombs, blast strength, bomb life, and constant planes for can-kick, blast strength, ammo, x and y position (CoordConv [5]) and three time planes (`obs_transformer.py:149-202`).

**Convolutron.** The original base CNN design is [Ross Wightman](https://github.com/rwightman)'s; the author extended it: smaller dimensions for the 11x11 board, agent-relative input (Centron), and a second instance with a different design as Futron. The policy, `FeedForwardPolicy20`, takes 11x11x44 input through three 3x3 convolutions of 32 filters, a 1000-unit layer and two 64-unit heads (`pommerman/agents/stable_baselines_agent.py:143-181`). It is trained with PPO2 from stable-baselines [3] (`n_steps=128`, 4 minibatches, learning rate 1e-4 in the training scripts; `stable_baselines_agent.py:1100-1142`). The learner is agent 0 (`CIRRIC_indiv.py:176-177`).

## 4 The partial model-based design

The policy itself is model-free. The model-based component is restricted by design to the dynamics that are hardest to learn from a sparse, delayed reward.

**Futron** is a separate Keras CNN with its own weights, trainer and server (`memtron.py:185-236, 373-420`). Its input is the two newest frames (11x11x40). It is fully convolutional. The model the submitted agent loads (`futron_model_01.keras`) has a 5x5 convolution of 32 filters and one of 10 filters, each followed by batch normalisation, then one 10-filter 5x5 convolution applied three times in sequence with shared weights, and a 5x5 output convolution with four sigmoid channels; it was trained with mean squared error and Adam (read from the model file). Two later models in the image use 12 and 7 filters.

**Several horizons.** The four output maps are flames at +1 step, and the union of flames over +3..+5 and over +6..+12 (`memtron.py:524-556`). Coarser windows at longer horizons lower the precision required of the model: it estimates whether a cell will be in flames within a window, not at a specific step.

**Histron as the data source.** Memtron keeps 15 frames and gives the policy only the newest 2, as a short frame stack like DQN's [30]. On each step the whole 15-frame window is written to Futron's memory (`memtron.py:1190-1197`, field 6). Futron's training pairs are built later from that window: frames 0 and 1 are the input, and the flames in frames 2 to 13 are the labels (`memtron.py:501-531`). Training uses all 8 rotations and reflections of the board (`memtron.py:627-676`). The name `HISTRON` first appears on 2018-10-19 (commit 8e78bab); on 2018-10-27 it became separate store and output lengths (commit b1c446f).

**Motivation.** The design moves the learning of flame dynamics from the policy to a supervised model (deck: Futron "removed the burden" of learning them). Labels exist on every frame, so the predictor receives a dense training signal, and the policy does not need to assign credit across the 10-tick bomb delay. Futron predicts no agent positions, to avoid conditioning the policy on the behaviour of particular opponents (deck).

**Relation to other work.** UNREAL [4] trains auxiliary prediction heads that share the policy's network. Futron instead has its own network, and its predictions are an input to the policy, not a shaping of shared features; the deck lists "multiheaded with policy" as future work. World Models [6] learn a full model and train a controller in its latent space. Futron is a much narrower forward model: one observation layer, a few horizons, no agents.

## 5 Curriculum training

**Rewarditron.** A reward is a string such as `0.5*woodburn+1.0*pueater+5.0*std+3.0*murder+1.0*theydie-team+4.0*kicker`. Each label names a preset of event factors, for example `woodburn` +0.05 per wood burned, `pueater` +0.1 per power-up, `kicker` +0.005 per kick, and `std` the game score (`forward_model.py:18-36, 920-1006`).

**Cirriculotron and Envirotron.** A training regime fixes seven values: weights for autokick, wood and blast strength; an environment stage; special flags; an opponent set; and a reward stage (`CIRRIC_indiv.py:298-528`). Environment options include starting with kick, random blast strength, start ammo, random bomb drops and a collapsing board. Each pass of a shell loop samples one environment and one opponent set, trains for a fixed number of steps, saves, and repeats (`CIRRIC_indiv.py:593-646`). Regimes were changed manually between runs; automatic progression is not implemented. The October plan states the intended progressions: from shaped reward to the game score, from long to short time limits, from individual to team ("family") reward, and from scripted opponents to self-play, with kick ability, start corner and board collapse shuffled throughout. It also records what the first stage teaches: starting with a bombing reward made the agent "addicted to bombing", while starting with bomb dodging taught it bomb types and moving bombs (planning spreadsheet, author's 2018 Google Sheet).

**Opponents.** The organisers' scripted SimpleAgent; **Stimpytron**, a modified SimpleAgent that, when every move is in range of a bomb, picks a random move that is not a dead end, which makes its behaviour less predictable; a pacifist variant that never bombs; copies of the learner's live weights (self-play, `wrap::0`); and saved checkpoints served over ZeroMQ, which reload as the trainer writes new weights.

**Immortatron** (first called Deathtron). In write mode the environment keeps its last 20 states; when the learner loses, it saves four of them from shortly before the loss. In read mode, each reset starts from a random saved state (`v0.py:239-277, 362-380`). This raises the frequency of rare, high-risk states in the training distribution. It was used in training runs (agents `imort01` to `imort03` and `-03-immort`); the `-03-immort` agent scored 0.433 against SimpleAgent in the author's evaluation, below the submitted agent (section 9), so it was not submitted.

## 6 Further components

**Rememberator: persistent memory and belief state.** The deck describes Rememberator as a Bayesian state estimator for the fogged board. The class was written on 2018-10-19 with the first Memtron (commit 8e78bab): it keeps a board-shaped memory that is reset per episode, updated on each step and appended to the policy's and Futron's inputs; its first version was to retain rigid walls seen earlier, and a `tick` method was to age memories (`memtron.py:980-1004`). It was switched off on 2018-10-21. The full-board observation is captured on every step and stored in every training record (`envs/v0.py:207-217`, `memtron.py:1172-1200`) as a target for belief learning. Two belief-state predictors were then designed: a context-free and a contextual "Pompredictor" that predict all 13 full-board layers from the partial observation, the contextual one also from its previous belief, which makes it a recurrent belief update (`memtron.py:241-284, 731-968`, 2018-10-21). The training design is recorded in issue #4, "training believinator" (2018-10-20): at run time the network maps the partial observation and its own previous belief to a new full-board belief; training it on the true previous board would not transfer to its own noisy beliefs, so it must be trained sequentially from the start of each episode. The 2018 "Instincts" design adds an explore-and-remember skill with fog-memory, memory-age and memory-uncertainty layers, an explorer environment and a reward for refreshing old memory (`pommerman-playground` wiki). The October plan rates a simplified first Rememberator as easy (planning spreadsheet). The predictor code was set aside on 2018-10-27 and not trained.

**Kaleidotron: board symmetry.** The Pommerman board is symmetric under the eight rotations and reflections of the square. `np_tumbler` applies all eight (`stats_help.py:70`, 2018-09-21), and Futron is trained on the eight-fold augmented data (`memtron.py:651-652`). For the policy, three pieces were built: a vectorised environment wrapper that presents every observation in all eight orientations (`kaleidoscope_env.py`, 2018-10-26; switched off); `tumble_action`, which maps actions between orientations, swapping left and right under reflection and cycling the four directions under rotation (`agentlibs.py:22-40`); and a rotation-equivariant policy head in which one shared layer scores the four movement directions from the four rotations of the local 3x3 neighbourhood, with separate heads for stop and bomb (`stable_baselines_agent.py:240-292`). Issue #10 (2018-10-27) works out where in the PPO2 roll-out and minibatch code the eight-fold views would be inserted; the October plan also lists rotational convolutions and symmetry augmentation of the DQN replay memory (marked ready). The submitted policy uses the simple head.

**Utilitron: decomposed reward.** The reward is computed as separate terms per agent from tracked event counts: kills, enemy and ally deaths, own death, power-ups, wood destroyed, kicks, jostles, invalid moves and bombs, survival time and the game score (`forward_model.py:55-69, 914-1128`). About 18 named reward systems weight these events, and a training regime mixes systems by a string such as `1.0*getkick+0.4*woodburn+0.4*pueater+6*std+3*theydie-team+1.0*kickcool+5.0*murder+0.5*anti-jostler`, the reward of the submitted agent (`CIRRIC_indiv.py:205`). About 30 numbered reward stages form the reward side of the curriculum. The terms are summed into one scalar for PPO. The October plan specifies the next step, a prediction auxiliary task with heads for the environment, the reward and several Q-values, which is also the deck's "Futron multiheaded with policy"; it was not built.

**Opponitron: opponents.** Opponent sets are sampled per training pass from weighted pools (`CIRRIC_indiv.py:71-163`): the organisers' SimpleAgent, Stimpytron, a pacifist that never bombs, copies of the learner's live weights (self-play), and earlier trained policies served over ZeroMQ, which reload as their trainers write new weights (`composite_agent.py:326-466`). This is self-play against a population of past policies. The Instincts design also lists enemy action prediction as a shared advanced skill. The 2018 design notes also define opponent archetypes by reward (wood killer, kicker, stalker and others), several of which exist as reward systems. The policy sees enemy and ally positions as separate input layers; a learned model of opponent behaviour was not built.

**Maskitron: action validity.** A design in the policy code specifies masking impossible actions before sampling: no move into a wall or wood, no bomb without ammunition, no move into or staying in flames, by multiplying the action distribution with a mask computed from the raw observation (`stable_baselines_agent.py:225-239`). It was not implemented. Training instead penalises invalid moves and bombs, which the environment tracks per agent (`forward_model.py:285-306`, reward systems `valid`, `validmove`, `valid_anxious`), and a "bombdodger" environment drops random bombs so the agent learns to escape them (`envs/v0.py:144, 332-342`).

**Compositron.** `CompositeAgent` mixes scripted and random behaviour for training opponents, and `PommitronAgent` was built to switch between specialised policies by rule. The development log of 14 to 16 November 2018 plans sub-agents for the game's phases: a start policy, a main policy that prioritises survival, wood and power-ups, a kicker, and a policy trained directly on the collapsing board, all derived from the best kicking agent (`pommerman-lab` wiki, `status.md`). The August plan goes further, to a meta-agent over several networks with a trained state-selector embedding. In the submission the switch is fixed to the start policy (`composite_agent.py:175-181`).

**Instincts.** An earlier design (August to September 2018) decomposes play into a minimal set of skills, each with its own input layers, training environment and reward: defence (flames and predicted flames, survival reward, the bomb-dodging environment), attack (enemy and ally layers, a "murder" environment, kill rewards), power-ups (power-up and wood layers, wood-burning and power-up environments), explore and remember (fog memory), and navigation (`pommerman-playground` wiki, `Instincts.md`). The reward systems and environment options of section 5 implement the defence, attack and power-up instincts.

## 7 Infrastructure

**Ztron** is the ZeroMQ layer: opponent agents and Futron run as servers, so training processes share them. One host ran on the order of 100 processes (inferred from the constants): 50 to 60 environment workers per training run, 15 Futron servers (ports 5550 to 5564), opponent pools of 8 servers on ports 7300 to 7600, and 20 evaluation workers reporting to a score server on port 9999 (`multipom.py`, `futron_serve_multi.py`, `multi_eval.py`, `pommerman/eval_server.py`). Training loops restart after crashes. The submission is a CPU-only Docker image (`run_sbl.sh`, `examples/docker-agent/Dockerfile.composite.003`). The author tried TensorForce [35], RLlib [33] and Dopamine [31] (including Rainbow [32]) before moving to stable-baselines PPO2 [3] on 2018-10-06.

## 8 Related work

**Pommerman.** The environment and its competitions are described in [1]. Other agents from the 2018 competitions include Skynet, a deep RL team that took second place among learning agents in the team competition, using reward shaping, curriculum learning and action pruning [7]; real-time tree search with pessimistic scenarios [8]; and continual match-based training [9]. Kartal et al. use action guidance from a non-expert demonstrator, shallow MCTS, to avoid catastrophic events [10], and add terminal prediction as an auxiliary task [11].

**Predictions as knowledge.** Horde learns many general value functions in parallel, each one a prediction about the agent's sensorimotor stream [12]. Multi-timescale nexting predicts thousands of sensor features at timescales from 0.1 to 8 seconds [13]. Futron is a small, hand-built case of the same idea: predictions of one feature, flames, at several timescales, learned apart from the policy. Unlike Horde, Futron learns by supervised regression on stored frames, not by temporal-difference learning. Dosovitskiy and Koltun predict future measurements at several horizons and choose actions from those predictions [14]. Imagination-augmented agents give the policy the output of a learned model as extra input [15], as Futron's maps are given to Pommitron's policy. Other uses of learned models include action-conditional video prediction [16], value prediction networks [17], Dyna [18], auxiliary tasks [4] and World Models [6]; see [34] for background.

**Starting from hard states.** Immortatron is close to methods that start episodes from chosen states. Backplay, also in Pommerman, starts from states late in a demonstration and moves the start point back as training goes on [19]. Reverse curriculum generation [20], learning from a single demonstration in Montezuma's Revenge [21] and Go-Explore, which returns to saved states [22], are related. Immortatron differs in its source of states: the agent's own recent losses, not a demonstration.

**Curriculum and self-play.** Training on an ordered sequence of tasks is curriculum learning [23]. Self-play against copies of the learner was central to emergent multi-agent skills [24], AlphaZero [25] and OpenAI Five [26].

**Reward design.** Shaping terms can change which policy is optimal unless they are potential-based [27]. The gap described in section 10 is an example of reward misspecification [28] and of specification gaming [29].

## 9 Results and limits

- **Result:** About 100 agents were submitted; 31 did well enough to enter the tournament, and Pommitron ranked 20th of those 31 (author; the deck gives "20 out of 31 in agent rankings").
- **Selection of the submitted agent.** The author's evaluation scored 11 candidate policies over 120 games each against SimpleAgent and against the pacifist opponent (`SCOREBOARD/scores.csv` in the submission image). The submitted `agent-ppo20-burn-005-selfteam-012-001-02-a` scored best on both: 0.717 against SimpleAgent and 0.842 against the pacifist. Its weights are in the private submission image, not in the public repository.
- **Evaluation logs** (`pommerman-lab` wiki, `agent-stats.md`, 16 to 21 November 2018). The submitted agent won 444, tied 114 and lost 38 of 596 team games against the author's benchmark opponents. An earlier agent (`selfteam-010`) scored 0.53 (wins minus losses per game) over 8,380 games against three SimpleAgents.
- **Effect of Immortatron.** After training from saved near-death states, the "death score" rose from -0.26 to -0.10, while its regular score fell from 0.53 to 0.32, and to 0.07 after further regular training; the author recorded that training against itself from these states "neutered the agent". The log lists further training of the submitted lineage after Immortatron, so its exact share in the submitted policy is not determined. The logs record self-play training at 370 to 420 frames per second, bomb-dodging training at 850, and 260 against 380 frames per second without and with GPU inference for Futron.
- **Futron** was not ablated, so its benefit is not measured.
- **Contribution to the environment.** The author added a keyboard player that waits for each input to the official Pommerman repository, for human play against agents (pull request #208, merged 30 April 2019, resolving issue #115: https://github.com/MultiAgentLearning/playground/pull/208).
- **Compositron**, the rule-based switch between several agents, is disabled in the submission (`composite_agent.py:175-181`). The submission is one policy.
- **Futron details:** one output channel duplicates another, so the +2 step is missing; training clears 7 input layers that inference does not; the train/test split is made after augmentation. Which trainer produced the served model file is not shown.
- **Software:** the code needs the 2018 stack (Python 3.6, TensorFlow 1.x, stable-baselines, Keras 2.2, CUDA 9).

## 10 Discussion

**Insufficient penalty for the agent's own death.** Through most of training, no reward preset penalised the agent's own death: the cost of dying was the loss of future shaped reward and the end-of-game result, while terms for enemy deaths and destroyed wood continued to pay. The author added explicit death penalties to the `murder` and `theydie` systems between 19 and 21 November 2018 (present in the submission image; published later in commit a6c33ce), and the submitted reward includes them. This matches the author's account that the agent "didn't care whether it died", a flaw found too late in training to remove fully. It is a small, concrete instance of specification gaming [29]: the optimised objective was the reward as written, not as intended, and no check was made of the behaviour that the sum of the terms rewarded.

**Missing kill credit for the learning agent.** The condition `if killer_agent_id:` treats agent id 0 as "no killer" (`forward_model.py:681`). The learner is agent 0, so it never received kill credit. A unit test with a known kill by agent 0 would have detected this.

**Silent failure on model load.** A failed load of the policy weights or of Futron yields a randomly initialised network without an error. Learned components need their own tests; the PPO score alone does not reveal a defect in the predictor.

## 11 Status of the 2018 deck's further items

| Item (deck) | Status in the code |
|---|---|
| Rememberator: belief state | Memory class built and switched off; full-board targets captured; belief predictors designed (section 6) |
| Maskitron: mask bad actions | Mask designed in the policy code; invalid-action penalties and dodge training used (section 6) |
| Futron multi-headed with the policy | Not built; Futron stays a separate network |
| Utilitron: multidimensional reward | Reward computed as about 18 named terms and mixed; per-term value functions not built (section 6) |
| Opponitron: model of agents | Opponent pools and self-play against past policies; no learned opponent model (section 6) |
| Kaleidotron: symmetry | Augmentation used for Futron; wrapper, action remap and equivariant head built, not used in the submission (section 6) |
| Megatron: parallel rollouts | 50 to 60 parallel environments per PPO run and process pools (section 7); no planning roll-outs |
| Pathtrons: explore roll-outs | Not in the code. The August 2018 concept list includes Monte Carlo tree search look-ahead for endgame and trapping skills; listed as "pathtron planning" among lower priorities in the development log of 14 November 2018, with a navigation skill and environment in the Instincts design. The 2018 navigation notes point to path-planning networks: Gated Path Planning Networks, a variant of value iteration networks [36, 37], and the Value Prediction Network [17]; from the slide text ("explore rollouts"), Pathtrons would roll out candidate paths before acting (inferred) |
| Bayesitron: Bayesian agent learned from memory | Not in the code as an agent. Its belief network ("believinator") and its training are designed in issue #4 (section 6). The 2018 belief-state notes specify a Gaussian evidence matrix per board layer, written by observations and decayed by a predictor of movement; the author's GitHub holds copies of MERLIN, an agent with unsupervised predictive memory [38], and of Bayesian-filtering notebooks from the same period. The contextual belief predictor (section 6) is the nearest built piece |
| Non-parametric agent | Not in the code |

## References

[1] Resnick, C. et al. (2018). Pommerman: A Multi-Agent Playground. https://arxiv.org/abs/1809.07124

[2] Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347

[3] Hill, A. et al. (2018). Stable Baselines. https://github.com/hill-a/stable-baselines

[4] Jaderberg, M. et al. (2016). Reinforcement Learning with Unsupervised Auxiliary Tasks. https://arxiv.org/abs/1611.05397

[5] Liu, R. et al. (2018). An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution. https://arxiv.org/abs/1807.03247

[6] Ha, D. and Schmidhuber, J. (2018). World Models. https://arxiv.org/abs/1803.10122

[7] Gao, C., Hernandez-Leal, P., Kartal, B. et al. (2019). Skynet: A Top Deep RL Agent in the Inaugural Pommerman Team Competition. https://arxiv.org/abs/1905.01360

[8] Osogami, T. and Takahashi, T. (2019). Real-time tree search with pessimistic scenarios. https://arxiv.org/abs/1902.10870

[9] Peng, P. et al. (2018). Continual Match Based Training in Pommerman: Technical Report. https://arxiv.org/abs/1812.07297

[10] Kartal, B. et al. (2019). Safer Deep RL with Shallow MCTS: A Case Study in Pommerman. https://arxiv.org/abs/1904.05759

[11] Kartal, B. et al. (2019). Terminal Prediction as an Auxiliary Task for Deep Reinforcement Learning. https://arxiv.org/abs/1907.10827

[12] Sutton, R. S., Modayil, J., Delp, M., Degris, T., Pilarski, P. M., White, A. and Precup, D. (2011). Horde: A Scalable Real-time Architecture for Learning Knowledge from Unsupervised Sensorimotor Interaction. AAMAS 2011. http://incompleteideas.net/papers/horde-aamas-11.pdf

[13] Modayil, J., White, A. and Sutton, R. S. (2011). Multi-timescale Nexting in a Reinforcement Learning Robot. https://arxiv.org/abs/1112.1133

[14] Dosovitskiy, A. and Koltun, V. (2016). Learning to Act by Predicting the Future. https://arxiv.org/abs/1611.01779

[15] Weber, T. et al. (2017). Imagination-Augmented Agents for Deep Reinforcement Learning. https://arxiv.org/abs/1707.06203

[16] Oh, J. et al. (2015). Action-Conditional Video Prediction using Deep Networks in Atari Games. https://arxiv.org/abs/1507.08750

[17] Oh, J., Singh, S. and Lee, H. (2017). Value Prediction Network. https://arxiv.org/abs/1707.03497

[18] Sutton, R. S. (1991). Dyna, an Integrated Architecture for Learning, Planning, and Reacting. SIGART Bulletin 2(4). https://doi.org/10.1145/122344.122377

[19] Resnick, C. et al. (2018). Backplay: "Man muss immer umkehren". https://arxiv.org/abs/1807.06919

[20] Florensa, C. et al. (2017). Reverse Curriculum Generation for Reinforcement Learning. https://arxiv.org/abs/1707.05300

[21] Salimans, T. and Chen, R. (2018). Learning Montezuma's Revenge from a Single Demonstration. https://arxiv.org/abs/1812.03381

[22] Ecoffet, A. et al. (2019). Go-Explore: a New Approach for Hard-Exploration Problems. https://arxiv.org/abs/1901.10995

[23] Bengio, Y., Louradour, J., Collobert, R. and Weston, J. (2009). Curriculum Learning. ICML 2009. https://doi.org/10.1145/1553374.1553380

[24] Bansal, T. et al. (2017). Emergent Complexity via Multi-Agent Competition. https://arxiv.org/abs/1710.03748

[25] Silver, D. et al. (2017). Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm. https://arxiv.org/abs/1712.01815

[26] OpenAI et al. (2019). Dota 2 with Large Scale Deep Reinforcement Learning. https://arxiv.org/abs/1912.06680

[27] Ng, A. Y., Harada, D. and Russell, S. (1999). Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping. ICML 1999. https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf

[28] Amodei, D. et al. (2016). Concrete Problems in AI Safety. https://arxiv.org/abs/1606.06565

[29] Krakovna, V. et al. (2020). Specification gaming: the flip side of AI ingenuity. DeepMind blog. https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/

[30] Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature 518. https://doi.org/10.1038/nature14236

[31] Castro, P. S. et al. (2018). Dopamine: A Research Framework for Deep Reinforcement Learning. https://arxiv.org/abs/1812.06110

[32] Hessel, M. et al. (2017). Rainbow: Combining Improvements in Deep Reinforcement Learning. https://arxiv.org/abs/1710.02298

[33] Liang, E. et al. (2017). RLlib: Abstractions for Distributed Reinforcement Learning. https://arxiv.org/abs/1712.09381

[34] Sutton, R. S. and Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed. MIT Press. http://incompleteideas.net/book/the-book-2nd.html

[35] Tensorforce. https://github.com/tensorforce/tensorforce

[36] Lee, L., Parisotto, E., Chaplot, D. S. et al. (2018). Gated Path Planning Networks. https://arxiv.org/abs/1806.06408

[37] Tamar, A., Wu, Y., Thomas, G. et al. (2016). Value Iteration Networks. https://arxiv.org/abs/1602.02867

[38] Wayne, G., Hung, C.-C., Amos, D. et al. (2018). Unsupervised Predictive Memory in a Goal-Directed Agent. https://arxiv.org/abs/1803.10760
