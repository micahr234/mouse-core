# Changelog

- Objectives now require the existing `objective_data["step_ids"]` mapping.
  Removed the duplicate `head_output_count` objective column; counts are derived
  internally. Updated examples, replay action selection and training metrics.

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Add `ReplayBuffer` for episode and decision sampling, including recent
  rollouts and token budgets. Use Python `random.Random` for replay, loading and
  augmentation. Seeds from NumPy-based loaders produce different draws.
  Ordered data loaders can restart at a saved index with `start_batch`.

- Packed batches now carry `head_token_ids` and `step_readout_ids` in place of
  boolean readout masks. `prepare_decode(embeds=..., tokens=...)` uses the packed
  positions to vectorize padding across streams.
- Add `MultiEmbedding.embed_packed` for CPU routing, combined table lookups and
  nonblocking transfers. Scope continuous decoder CUDA capture checks to the
  recording thread so independent workers can copy results to the host.

- Update continuous decoding for Transformers 5.27's explicit KV tensor metadata
  API. Preserve shared paged storage and report cache allocation failures with
  the configured pool size. Require Transformers 5.27 and update the optional
  kernels dependency to 0.19.

## [1.0.0] - 2026-12-07

- Releases are distributed through GitHub tags; automated PyPI publishing is disabled.

- Require custom MLP and reasoning norms to receive the loaded backbone's
  explicit RMSNorm epsilon, with no independent default or missing-field fallback.
  Update all example callers, including the diffusion head.
- Use the normal pretrained text-table newline embedding for sequential reasoning,
  matching ordinary DQN. Remove the dedicated reasoning vocabulary, trainable
  start table, and its optimizer group from training and inference examples.
  Continuation latents pass through input RMSNorm and the shared gated MLP.

- Require an explicit minimum reasoning depth in `SequentialReasoner` and
  `value_reasoning_loss`. All-token supervision masks environment actions before the
  minimum and think at the maximum in generation and Bellman targets. Save
  the minimum in example checkpoints and restore it without fallback.

- Make continuous paged KV generation mandatory in the FrozenLake examples;
  remove their generation-backend option. Keep uncached generation only as a
  generic library reference for tests. Group `GAMMA_THINK` with the other
  objective discount factors in the unified reasoning example.

- Add `MouseOptimizer`: named groups explicitly contain online modules, learning
  rates, target modules and Polyak schedules. One selectable optimizer and its
  settings (including weight decay) apply globally. One step validates all groups, updates the
  online parameters, then averages their targets. Preserve LoRA trainability,
  support packed-head rates and checkpoint schedule position, and migrate every
  training notebook to the same optimizer path.

- Explain continuous decode allocation failures with the requested KV capacity,
  query budget, active-row limit, and cache dtype; preserve the original memory
  error and never silently shrink episode history.

- Standardize every Procedural FrozenLake training notebook on eight complete
  outer episodes per batch, including all inner repeats. GRPO retains its final
  partial batch.

- Add `sample_budget` to `DataLoader` and `EpochDataLoader` to batch a fixed number
  of complete samples independently of token length. Sample boundaries and
  eligibility remain caller-defined; epoch passes retain their final partial batch.

- Initialize sequential reasoning's learnable per-element input RMSNorm scale to
  `0.02`, shared by generation and training forward calls.

- Align all training examples with example 02's optimizer and target conventions.
  Autoregressive and sequential DQN now use MouseCore AdamW, separate embedding,
  backbone, and head learning rates, and component-specific Polyak rates, with
  an explicit rate for the extra generation head. Standardize loader controls,
  transform names, gradient clearing, work-count validation, and offline cleanup.
  Add CPU regression checks for independent target rates in every DQN example.

- Sequential generation returns complete `ReasoningBatch` token sequences for
  ordinary online and target forward calls. Only generated positions enter the
  history, without post-stop branches. Forward reconstructs differentiable
  residual sums or repeated-token representations without generating tokens.

- Generate sequential reasoning only with the online model. Replay that same
  history through online and delayed transformers. All-token supervision backs
  up environment transitions from the next observation's first reasoning state;
  last-token supervision uses its final state.

- Use the standard `DataLoader` in reasoning examples 23 and 25. Remove manual
  episode lists and batch packing; format sampled events through the tokenizer
  and let the loader supply objective mappings. Save and reload the same packing
  tokenizer for autoregressive evaluation in example 15.

- Give every example the same section order and code formatting. Separate
  tokenizer construction, replay setup, and model construction; expand tokenizer
  fields consistently and document the layout in `examples/README.md`.

- Align notebook run functions around notebook-owned models, optimizers, replay
  and settings. Reasoning examples now use `run_train(num_steps=...)`; training
  functions return detached losses and metrics, and save sections share one title.

- Standardize example outputs on Hugging Face: update local-only saves in examples
  19 and 21–25, add the missing upload in 20, and load reasoning bundles from Hub
  repositories in example 15. Preserve tokenizers, action tables and inference settings.

- Make reasoning examples 23 and 25 strictly offline: load recorded event stores,
  generate reasoning over sampled episodes, and train. Move their environment
  evaluation to standalone checkpoint-loading sections in example 15.

- Add `Model.generate` as the common inference wrapper. Sequential generation
  can reuse caller-owned episode caches, retaining the generated reasoning
  history between actions until episode reset. Training replays that same history.
  Fixed-budget reasoning always executes the full budget; adaptive reasoning
  chooses an environment action or `think` and masks `think` at the hard cap.

- Share token and sequential inference scheduling through `models.generate`, with
  immediate admission into finished slots, stable request IDs, configurable
  concurrency and cache budgets, and cache cleanup on failure.

- Add `SequentialReasoner` with explicit `residual_connections`, minimum/maximum
  depth and `adaptive_depth`. One FrozenLake reasoning example, 25, independently
  selects `REASONING_LOSS = "all_tokens" | "last_token"` and residual connections.
  All-token supervision uses `value_reasoning_loss`, an A+1 environment/think head
  and adaptive depth. Last-token supervision uses `final_reasoning_loss`, an
  A-action head and equal minimum/maximum depths, with no learned stopping head.
  Either loss can use residual accumulation or repeated copies of the same initial
  reasoning token; repeated-token outputs are never fed back. Think transitions
  use a required `gamma_think` and cost per continuation; final-only supervision
  subtracts the total cost `c * (K - 1)`. The first step is free and reported
  environment rewards exclude internal costs. Residual feedback detaches before
  trainable normalization; context embeddings and residual sums remain
  differentiable. Both recurrences support one packed training replay and
  continuous paged generation. Token fields declare `autoregressive=True` to
  select the start embedding and preserve `autoregressive_mask` through
  streaming, batching, token caches and saved specs. Save the explicit loss,
  recurrence and depth settings and load the unified checkpoint in example 15.
  Remove the superseded residual, value and combined variant notebooks.

- Simplify batch names to `head_mask`, `sequence_ids`, and `step_ids`.
  Sequential objectives accept `sequence_ids=` and `step_ids=`; examples and
  tests use the same names throughout.

- Accept all installed PyTorch Inductor training compiler modes rather than
  restricting selection to previously benchmarked presets.

- Add selectable training compiler modes: off or any installed PyTorch preset;
  safely replace or disable a prior selection.

- Use max autotuning without CUDA graphs for compiled training. Restrict Polyak
  averaging to trainable online parameters; skip frozen and shared self-updates
  while preserving validation before mutation.

- Finalize shared sample-check memory before interpreter teardown, including
  caches retained by replay stores through shutdown; avoid NumPy-dependent destructors.

- Cache sampling indexes and eligibility for unchanged stores. Make finite
  JSON-object validation automatic in both loaders; remove the validation hook.
  Range and eligibility functions belong to callers, and all training notebooks
  define them beside their loader. Remove library episode/step sampling policies.
  Share cached outcomes across workers and loader rebuilds, preserve unchanged
  outcomes after appends, and reconsider growing tails. Add deterministic sampling,
  malformed-payload, cache-lifetime, and startup/batch benchmarks.

- Keep imported event stores backed by Hugging Face datasets, sharing existing
  Arrow buffers across snapshots. Validate imports in bounded batches, retain
  persisted JSON encodings, and buffer live appends without rebuilding offline
  rows. Add a reproducible startup
  benchmark and disk-backed snapshot/worker parity tests.

- Reject model class, state-key, and tensor-shape mismatches before loading weights.

- Move step/prediction mappings to `objective_data`; use `head_mask` for model readouts and sample one action per prediction.

- Replace `TokenBatch` with TensorDict inputs and return TensorDict objective
  labels. Use dictionary access and `.to(device)`; shapes give derived counts,
  and `num_sequences` retains empty decode rows. Remove batch construction
  validation and the conversion cache. Shared-memory process workers retain
  bounded reusable slots. Add `tensordict` as a runtime dependency.

- FrozenLake collection prefixes non-input payload fields with `_`, including
  supervision labels and outer episode controls. Matching tokenizers use explicit
  objective aliases, and event readers accept explicit `EnvironmentProtocol`
  field names. Underscores do not change tokenization behavior.

- Augmentation uses `type="discrete_permute"` for categorical permutations; remove
  the separate `permute` flag. Plain `discrete` retains masking/copying behavior.

### DataLoader process workers and batch API
- Positive `num_workers` now uses persistent spawned processes with reusable,
  bounded shared-memory result slots on standard Python. Notebook-local callbacks
  are serialized once per worker; augmenter synchronization is worker-local.
- Remove `DataLoader.batch_size`: each event/token budget caps the whole batch.
- `DataLoader`, `EpochDataLoader`, and `pack_token_batch` return
  `(inputs, objective_data)`. Step boundaries live in `objective_data["sequence_ids"]`
  eliminating the duplicated third return value.
- Install scripts and CI use standard Python 3.15 without `PYTHON_GIL=0`.
  The `all` extra includes `kernels`.

### Added
- Subclassable PyTorch `Model`: define architecture in `forward()` with ordinary
  modules, branches, residual paths, and `nn.Sequential`. Action selection
  lives in the implementation's `get_action()`, with an optional discrete helper. Each implementation calls its embedding, backbone, projection, and readout modules directly. No graph schema, executor, or diagram generator is needed.
- One public `MLP` class replaces separate projection, regression, and classification heads;
  scalar regression uses `out_features=1`. Training notebooks expose
  `LR_PROJECTION` and `POLYAK_TAU_PROJECTION`.
- `DiscretizedActionHead` produces one Q-value per row of a fixed continuous
  action table. `discrete_to_continuous` decodes IDs; `continuous_to_discrete`
  quantizes by Euclidean distance (ties choose the lowest ID). The table is a
  non-trainable buffer saved with the model and restored by `load_model`.
  Example 19 uses this head for Pendulum DQN, with continuous torque in the
  transformer history and discrete IDs in the objective.
- Tokenizer ``type="token"`` tokenizes a literal ``format`` to one
  token ID. Zero or several tokens raise. It has no
  ``input_field`` and rejects ``max_tokens``. Example readouts use
  ``format="\n"`` and ``head_output: True``.
- Tokenizer ``type="numeric"`` tokenizes ``format=`` as literal text
  to one token and stores the number on ``values``. Zero or several
  tokens raise. The word field is text; ``{field}`` is rejected.
  ``fourier_min`` and ``fourier_max`` map
  the number from that window onto ``[-1, 1]`` with no clipping.
  Pass ``num_frequencies`` when building the embedding and it adds a
  Fourier projection of that scaled value onto those token
  embeddings. The projection starts with random weights scaled to
  match the token table RMS, so numeric values are represented from
  initialization. Omit ``num_frequencies``
  and a batch that contains numeric tokens raises.
  ``examples/18_train_offline_cartpole_dqn.ipynb`` uses one character
  per CartPole observation element (``x``, ``v``, ``t``, ``w``) and a
  ``token`` comma between the action and those characters.
- Text fields accept ``input_index``. The field reads that element of a
  1-D vector and renders it as one scalar. Repeat ``input_field`` with
  a different ``input_index`` for each element; fields still emit in
  ``input_fields`` order. A vector without ``input_index`` raises, and
  a scalar with ``input_index`` raises. Numeric fields use the same
  index to pick the scalar that the Fourier add carries.
  ``examples/17_collect_cartpole.ipynb`` stores random CartPole
  observations as that vector.

### Changed
- Initialize numeric Fourier projections with nonzero random weights scaled
  to the token table RMS. The expected initial Fourier norm matches the RMS
  token norm independently of the number of frequencies.
- Cached decode packs directly into its final padded layout, removing an extra
  allocation and copy. Simplify token-count bookkeeping and latent-reasoner
  outputs; update examples and documentation for the explicit agent API.
- Each DQN `DelayedAgent` reuses its corresponding `Agent.forward` with its own
  modules and explicit backup heads. The n-step example now copies the embedding
  and backbone and runs a full delayed forward, with independent interpolation
  rates for both modules (default `0.1`).
- Training notebooks give the embedding its own `LR_EMBEDDING`. DQN examples
  use `POLYAK_TAU_EMBEDDING` and pass `embedding_tau` independently of the
  backbone rate. Existing copied modules retain their previous default rates.
- Replace modality IDs, name tables, and maps with an explicit boolean
  `numeric_mask`, emitted by the tokenizer and preserved through packing.
  Token inputs are now `token_ids`, `numeric_values`, `numeric_mask`,
  `sequence_ids`, `head_token_ids`, and `step_ids`. Embedding accepts
  token IDs alone, or paired numeric values/mask for Fourier features.
  Remove unused per-modality positions and `ModalityInfo`. Cached outputs use
  `head_valid_mask`; token-level attention and packing accept `sequence_ids`.
- Custom agents return plain dictionaries for predictions, backbone states, token
  indices, and optional decode state. `ModelOutput` is removed; callers use key
  access and explicit token indexing.
- Agents immediately unpack prepared inputs into named tensors.
  Embedding and cached-decode helpers accept those named inputs directly.
- Embeddings are constructed independently with `Embedding(pretrained=...)` or
  `Embedding(vocab_size=..., hidden_dim=...)`. Token tables and numeric Fourier
  features belong to that module; backbones own only sequence-processing weights.
- `DelayedAgent.polyak(online=..., ...)` explicitly updates each named module with
  `polyak_update(target=..., source=..., tau=...)`, a small parameter-loop helper.
  The generic `model_polyak` API and its module mapping machinery are removed;
  no updater or parameter pairs are stored. Examples construct the delayed agent
  immediately after the online agent.
- Custom agents move token tensors to the model device before embedding. The
  embedding consumes prepared tensors without moving them, and cached decode
  and reasoning reuse the prepared input metadata.
- DQN requires `backup_value_predictions` and `backup_action_predictions` Q-score
  tensors, with detached backup inputs; the `double` switch is removed.
  Examples define a separate `DelayedAgent` whose `polyak()` method updates
  value and action heads from the same online value head at independent rates.
- Each example agent declares and calls named heads explicitly. The three-horizon
  example uses short, medium, and long heads. Head tokens are selected with
  explicit indexing or `gather` at the tokenizer-provided indices.
- Model forwards explicitly call separate embedding and backbone modules with plain
  tensors. Packed sequence IDs, masks, decode caches, and latent insertion are explicit;
  the architecture-owning token encoder is removed. Independent embedding
  construction loads or initializes its own token table.
- Examples always use the projection stack, with unconditional projection
  learning-rate and delayed-model update settings.
- Separate model execution from checkpoint and Hub helpers in `models.io`,
  share SwiGLU building blocks, and remove unused helpers and `HeadSpec`.
  Examples use consistent setup sections, constant names, and grouped model,
  training, learning-rate, and target-interpolation settings.
- Transformer backbones remove their final output norm. Projection and
  prediction instances retain mandatory input RMSNorms. Prediction `scale` affects
  only the final linear initialization; projection instances omit it.
- The concrete transformer is `Backbone`; its abstract interface is `BaseBackbone`.
  Old backbone and head names have no compatibility aliases. Agents choose
  predictions directly in `get_action()`, with no action-source setting.
- Model checkpoints store only online weights and configuration, never optimizer
  state or delayed copies. `mouse-core-model-v3` requires a constructed `model=` at load time;
  no default architecture or reconstruction is provided.
  There is no legacy loader.
- `model.copy(modules=[...])` preserves the subclass and copies selected modules,
  sharing the rest. LR and Polyak rates use standard dotted module paths.
  Polyak parameter pairing happens once when binding.
- ``value_gap_gate`` accepts ``beta=0`` as the hard-cutoff limit: adjusted
  gap zero continues with 1, and a negative gap cuts with 0. Ties avoid
  division by zero; negative and non-finite beta values remain invalid.
- Minimum Python is **3.15** (free-threaded ``3.15t``). Dependency floors
  raised to current releases (``torch>=2.15.0``, ``numpy>=2.5.4``,
  ``transformers>=5.19.0``, ``tokenizers>=0.23.3``, ``datasets>=5.1.0``,
  ``huggingface_hub>=2.2.0``, ``gymnasium[toy-text]>=1.4.0``,
  ``ipykernel>=7.4.0``, ``matplotlib>=3.11.2``). ``torch`` 2.15 wheels for
  this interpreter are installed from the PyTorch test index. The CUDA
  page pool calls ``libcuda`` directly; ``cuda-bindings`` has no
  free-threaded 3.15 wheel.
- Example text fields write the episode number as ``,episode {field+1}``
  (episode index 0 renders as episode 1). The GRPO example clears a trunk
  context when ``task_index`` changes, so a new map does not condition on
  the previous one. Example ``MLP`` initial ``scale`` is
  ``1.0``.
- Example group prefixes state the step cap for an episode with
  ``MAX_STEPS_PER_EPISODE`` for both CartPole and FrozenLake.
- Example group prefixes say to predict the value of all actions at the
  end of each line, and put the step pattern on the next line.
- FrozenLake and CartPole training notebooks set ``POLYAK_TAU_BACKBONE = 0.1``,
  ``POLYAK_TAU_PROJECTION = 0.01``, and ``POLYAK_TAU_VALUE = 0.001``.
  The n-step example uses the same embedding/backbone defaults and copies
  both modules, the projection, and the value and action heads.
- Text ``format=`` is an f-string. The step value is the name ``field``,
  so ``{field+1}`` and ``{field:.3f}`` both render. A const ``format=``
  has no step value: the word field is text, and ``{field}`` is
  rejected. ``{{`` / ``}}`` are still a literal brace.
- Live environments are mouse-gym only. ``step`` returns
  ``(observation, reward, terminated, truncated, info)``. DQN and PPO
  read ``terminated`` and ``truncated`` (bool, or int ``0`` / ``1``)
  through ``terminated_key`` / ``truncated_key``. A false flag
  contributes scale ``1``, shift ``0``, and gamma ``1``. Both flags
  can be true; the extras multiply. ``boundary_discount`` takes
  ``gamma_step``, ``gamma_terminated``, and ``gamma_truncated``.
  ``boundary_reward`` and ``boundary_value`` take the matching
  ``*_terminated_*`` and ``*_truncated_*`` scale and shift.
  ``SpObjective`` requires ``mask_key`` (``None`` disables the skip).
- Example notebooks wrap the Gymnasium env in ``RepeatTaskEnv`` and
  pass it to mouse-gym with ``env_fn``. Mouse-gym ``terminated`` /
  ``truncated`` are the task. Inner episode ends stay on the
  observation and are copied onto the row as ``episode_terminated``,
  ``episode_truncated``, and ``episode_ended``. The collector assigns
  ``task_index`` and ``episode_index``. Text fields emit ``,terminated`` /
  ``,truncated`` for those episode bools, and ``,episode {field+1}`` when ``episode_start``
  is true or at group start. Training discounts use
  ``gamma_terminated=0.0`` and ``gamma_truncated=0.0``, so the return
  stops at the task and continues across inner episodes. DQN notebooks
  pass both backup prediction tensors and ``cross_group_backups="fault"``. The PPO
  notebook passes ``cross_group_backups="fault"``. A task-ending γ of
  ``0`` does not read past the group, so ``"fault"`` does not raise on
  a complete task. The ``examples`` extra installs ``repeat-task-gym``.
- Objective ``__call__`` returns ``(losses, metrics)``. ``losses`` is
  a dict of 0-dim tensors. Callers sum the terms they train.
  ``DqnObjective`` uses ``action_value``. ``PpoObjective`` uses ``ppo``,
  ``GrpoObjective``
  uses ``grpo``, ``SpObjective`` uses ``action``, and ``SvObjective``
  uses ``value``.
- ``pack_token_batch`` and ``DataLoader.next_batch`` return
  ``(inputs, objective_data, sequence_ids)``. ``sequence_ids`` is int64
  ``[N]``, one id per step. It is not a key in ``objective_data``.
  Each sample the loader keeps in a batch gets a distinct id, and
  every step of that sample shares it. ``DqnObjective``,
  ``PpoObjective``, and ``GrpoObjective`` take it as required
  ``sequence_ids=``. Packed attention and pair weights stop where the
  id changes. Token ``sequence_ids`` carry the same id.
- A sample is one group. ``DataLoader`` requires ``sample_field``:
  a sample is every contiguous row that shares one scalar value in
  that column. Pass exactly one of ``samples_budget`` (steps) or
  ``token_budget`` (packed tokens), plus ``batch_size``. Each fill
  adds whole samples until the next sample would pass the budget. A
  sample that does not fit is left out, including a first sample that
  alone is over the budget (that raises). Each kept sample gets a
  unique ``sequence_ids``. Attention and TD / PPO / GRPO pair weights stop
  where that id changes. Training examples pass ``sample_field="task_index"``,
  ``token_budget``, and ``batch_size=1``.
- ``pack_token_batch`` and ``Tokenizer.pack_rows`` take required
  ``continuing``. ``None`` emits ``group_start`` tokens on the first
  step of each sequence. ``True`` for a sequence means that sequence
  already has cached tokens, so the prefix is not emitted again.
  Online rollouts reset the context and ``DecodeCache.reset_rows``
  when ``sample_field`` changes, then pack the new sample with
  ``continuing`` false.
- ``Polyak`` is replaced by ``model_polyak(online=, delayed=)``, which
  binds an updater called with ``tau_heads=`` and ``tau_backbone=``.
  Delayed weights stay on the delayed model.
- Training notebooks step the heads and the backbone in separate
  ``AdamW`` groups (``LR_HEADS``, ``LR_BACKBONE``). The reasoning
  notebook's reasoner uses ``LR_BACKBONE``.
- ``AdamW`` ``params`` may be a list of param-group dicts. A group
  requires ``params`` and may set ``lr`` and ``weight_decay``; omitted
  keys use the constructor values. A flat parameter list is unchanged.

### Removed
- The separate ``watkins_gate`` function and export. Use
  ``value_gap_gate(beta=0.0, normalize=False, policy_delayed=False,
  value_delayed=False, bias=0.0)`` for the same online greedy hard cut,
  including ties. Compose it with ``lambda_gate(td_lambda=...)`` through
  ``general_gate`` to apply TD λ on top of the value-gap cut.
- DQN reward centering. ``ConstantHead`` is gone. ``DqnObjective`` no
  longer takes ``reward_center=`` or ``delayed_reward_center=``. The
  backup is ``G = r + γ V``. ``metrics["in_run_delta"]`` is gone.
  ``examples/16_train_offline_reward_centering_dqn.ipynb`` is gone.
- Tokenizer ``type="token"`` no longer reads an integer ``input_field``
  and emits that integer as a vocab id. ``token`` is a literal
  ``format`` that must be one token ID.
- Tokenizer input fields no longer take ``output_field``. A const is
  ``format=`` with no name. An image modality is named by its
  ``input_field``. Two fields that read the same ``input_field``
  (and the same ``input_index``, when set) are rejected.
  ``objective_fields`` still take an optional ``output_field``.
- ``DataLoader`` ``sample_start`` and ``sample_end``. A sample is a
  contiguous ``sample_field`` run.
- ``grouping_field`` on ``Tokenizer``, ``StepTokens``, ``TokenBatch``,
  and the TD / PPO / GRPO objectives. ``grouping_ids`` no longer cut
  packed attention, cached decode, or RoPE. ``prev_grouping_ids`` is
  replaced by ``continuing``.
- ``DataLoader`` ``sequence_length`` and ``total_batches``. A batch is
  one of ``samples_budget`` (steps) or ``token_budget`` (packed tokens).

### Fixed
- ``load_stores_from_hub`` loading a store whose name contains a hyphen no longer fails split-name validation.

### Added
- Tokenizer ``when=`` is a callable ``ctx → bool``: the step dict plus
  injected boolean ``group_start``. Ordinary emission uses
  ``group_start=False``; pack-time ``group_start_*`` uses ``True``
  (ordinary wins when both are true). OR of emit reasons is written
  inside the callable with ``|`` / ``or``. Named module-level
  callables round-trip through ``save_tokenizer`` / ``load_tokenizer``
  as ``module:qualname`` refs. Notebooks define those predicates
  inline (``on_group_start``, ``on_reward_nonzero``).
- ``best_action(q)``: integer action id per row, uniform among finite
  maxima (``-inf`` padding never selected). ``SpObjective`` callers that
  distill from Q* run this outside and pass the ids as ``targets=``.
- ``MLP`` / ``MLP`` take required
  ``propagate_gradient`` in ``[0, 1]``. ``1`` is full gradient from
  the head into the backbone; ``0`` detaches the pooled hidden state
  so the backbone gets none; values in between keep the forward value
  as ``h`` and scale the backbone gradient by ``propagate_gradient``.
  The head's own parameters still train. Saved in the model config.
- ``DqnObjective`` metrics ``backup`` and ``backup_weight``: detached
  per-row Bellman target ``G`` and its row weight, the same tensors
  the loss uses. Callers log those instead of rebuilding the backup.
  ``in_run_backup`` is ``backup`` on the rows with ``backup_weight > 0``.
- ``cross_group_backups`` on ``DqnObjective`` and ``PpoObjective``.
  Required: ``"bootstrap"``, ``"ignore"``, or ``"fault"``. For any
  horizon, the last step of a task is not updated when its target
  depends on the next step's value. It is updated when the target does
  not. ``"bootstrap"`` fills the value on the step before a group
  boundary (end of the batch, or a ``sequence_ids`` break: a chunk
  boundary, time limit, or truncation whose rest was not sampled), so
  that step is updated from that value and stays. ``"ignore"`` leaves
  that off-data value out of the target and leaves the step out of the
  loss and out of logged metrics when the factor on it is non-zero.
  ``"fault"`` raises on that step instead. A terminated or truncated γ of ``0``, or a
  horizon that puts no weight on that value, does not depend on it, so
  the step stays and ``"fault"`` does not raise. An earlier step whose
  backup stays inside the task stays either way.
- ``general_gate(gates=)`` multiplies DQN continuation matrices. Each
  entry is the product of the gates at that step, so a return continues
  only where every gate continues.
- ``value_gap_gate(beta=, normalize=, policy_delayed=, value_delayed=, bias=, eps=)``:
  DQN continuation on detached Q (after ``value``). ``policy_delayed``
  picks ``a* = argmax`` (online or delayed). ``value_delayed`` scores
  ``V = Q(s, a*)`` and the taken action (online or delayed). Either
  flag, or both, reads delayed Q, passed to the gate as ``q_delayed``.
  The signed gap is ``Q(s, a_taken) - V``. ``normalize=True`` divides
  by ``|max_a Q| + eps`` on the value Q and requires ``eps``.
  ``normalize=False`` uses the raw signed gap and takes no ``eps``.
  ``bias`` is subtracted and the gap is capped at ``0``.
  ``c = 2 ** (gap / beta)``. A gap of ``0`` continues (``c = 1``).
  A gap of ``-beta`` continues at ``1/2``. A larger ``beta`` is a
  softer cut. A negative gap bootstraps the delayed state value.
  ``examples/14_train_offline_value_gap_dqn.ipynb`` is the same offline
  loop as ``02`` with this gate.
- ``DqnObjective`` requires ``double``. ``False`` bootstraps from delayed
  Q (max, or ``α logsumexp``). ``True`` is Double DQN: detached online Q
  chooses the action and delayed Q evaluates it. ``temperature=0`` reads
  delayed Q at the online argmax (lowest index on ties, same as
  ``get_action``). ``temperature > 0`` is ``E_π[Q_delayed] + α H[π]``
  for ``π = softmax(Q_online / α)``.
- ``Model.pool(output=)`` gathers last-layer states at
  ``head_output_indices`` for ``Model.head(h=)``. Use it when
  ``copy(..., backbone=False, reasoner=False)`` so delayed heads read
  the online stream without a second backbone pass.
- ``boundary_discount``: ``gamma_step`` × terminated extra × truncated
  extra. ``gamma_step`` multiplies every transition; a false flag
  contributes ``1``. Both flags can be true, and the extras multiply.
  Pass it as ``discount=`` to the DQN-family and PPO
  objectives, or any ``discount(**objective_data)`` returning
  per-step γ. ``discount=None`` skips the call and uses ``1``.
- ``affine_reward``: ``scale * reward + shift``. Shared by the
  DQN-family and PPO objectives (with ``boundary_discount``) in
  ``mouse_core.objectives``. Pass it as ``reward=``, or any
  ``reward(**objective_data)`` returning per-step r. ``reward=None``
  skips the call and uses the ``reward`` column.
- ``boundary_reward``: ``(scale × terminated scale × truncated scale) *
  reward + shift + terminated shift + truncated shift``. Scale extras
  are ``1`` and shift extras are ``0`` when the flag is false. Both
  flags can be true, and the extras multiply (shifts add). Pass it as
  ``reward=``.
- ``affine_value``: ``scale * value + shift`` on a Q / V tensor.
  Shared by the DQN-family and PPO objectives. Pass it as ``value=``,
  or any ``value(value=..., **objective_data)`` returning the same
  shape. ``value=None`` skips the call and leaves Q / V unchanged.
- ``boundary_value``: ``(scale × terminated scale × truncated scale) *
  value + shift + terminated shift + truncated shift``. Scale extras
  are ``1`` and shift extras are ``0`` when the flag is false. Both
  flags can be true, and the extras multiply (shifts add). Pass it as
  ``value=``.
- ``Backbone``: one public transformer backbone. ``pretrained=``
  inspects the Hub config. Packed Flex / varlen / padded kernels run when
  every layer is a Llama/Qwen3-shaped softmax block (including other
  packed-compatible stacks such as Qwen2). Other maskable softmax
  decoders use HuggingFace ``forward`` with the grouping mask and
  require ``train_kernel="reference"``. Hybrid / linear / sliding-window
  stacks raise — grouping would be silently wrong. From-scratch stacks
  pass ``architecture="qwen3"`` or ``architecture="llama"``.

### Changed
- Example notebooks and ``bench/bench_dataloader.py`` rename the
  FrozenLake prompt constant ``GROUP_PREFIX`` / ``_GROUP_PREFIX`` to
  ``group_prefix`` / ``_group_prefix``.
- ``_packing_plan`` keeps ``max_seqlen`` as a 0-dim on-device tensor.
  ``packed_forward`` materializes a Python int only for ``varlen`` /
  ``padded`` (kernels that need a size); ``flex`` / ``reference`` never
  host-sync that value on the train step.
- ``DqnObjective`` and ``SpObjective`` keep scalar metrics as detached
  0-dim tensors instead of ``tolist()`` / ``loss.item()`` every call
  (including the data-policy ``SpObjective`` path). Loggers can
  ``.item()`` at log time.
- Training examples and ``bench/bench_dataloader.py`` define
  ``full_task_start`` / ``full_task_end`` inline and pin
  ``sample_start`` / ``sample_end`` so each packed sequence is one
  full task (episode-0 start through mouse-gym ``terminated`` or
  ``truncated`` inclusive).
  Example ``SEQUENCE_LENGTH`` is ``MAX_TASK_EPISODES * MAX_STEPS_PER_EPISODE``
  (a safety cap so the end-match wins). Incomplete ``sample_end``
  starts are skipped rather than truncated (see Changed above).
- Tokenizer fields use inline condition callables in each notebook:
  FrozenLake prompt via ``on_group_start``, reward zeros via
  ``on_reward_nonzero``, inner episode flags via
  ``on_episode_terminated`` / ``on_episode_truncated``, and
  ``episode_index`` via ``on_episode_start``.
- ``SpObjective`` / ``SvObjective`` take supervised labels as call-time
  ``targets=`` (action ids for hard CE; Q vectors for SV), matching DQN
  ``predictions=`` / ``delayed_predictions=``. ``targets_key`` is
  removed. DQN / PPO / GRPO reject ``targets=``. Env-column keys
  (``action_key``, ``mask_key``, …) are unchanged.
- ``SpObjective`` is hard CE only. Soft modes (``ce-soft-*``, ``js``,
  ``kl-*``), ``loss_type``, and ``temperature`` are removed.
  ``examples/09_train_offline_sp.ipynb`` calls ``best_action`` on
  ``info_q_star`` and passes those ids as ``targets=``.
- Objective ``__call__`` metrics are ``dict[str, float | Tensor]``.
  Scalar diagnostics stay floats; DQN also returns tensor fields.
- ``Objective`` is generic over its call signature. Concrete and custom
  subclasses declare their required keyword-only inputs on ``__call__``.
  Each built-in objective raises ``TypeError`` when a tensor it reads is
  missing or when it is given a prediction tensor it does not use.
- ``Backbone.hidden_dim`` is an abstract property returning ``int``.
- ``DqnObjective`` checks a gate's type and shape only. Values in
  ``[0, 1]`` stay the gate's contract; the objective does not reduce
  the ``[N, N]`` matrix back to the host on each forward.
- ``nstep_gate(n=)`` is the n-step continuation: ``1`` on
  ``t < s < t + n``, else ``0``. ``lambda_gate(td_lambda=)`` is the
  λ-return to the end of the run. ``watkins_gate`` cuts where the
  taken action is not an online argmax. A finite horizon, λ, and the
  Watkins cut are separate gates.
- ``lambda_gate``, ``nstep_gate``, ``watkins_gate``, ``value_gap_gate``, and
  ``general_gate`` return ``[N, N]``
  and raise when ``q`` has fewer than 2 steps or ``action`` is not
  shape ``[N]``. A short batch is an error, not a zero continuation.
  Row ``t``, column ``s`` is the continuation at step ``s`` for the
  return that started at ``t``.
- ``Model.copy`` replaces ``Model.delayed_copy``. The method copies
  the model; Polyak averaging is what delays the weights.
- ``DataLoader`` reseeds the transform once per sampled sequence, not
  once per batch. Generation is ``k * batch_size + sequence_index``, so
  two windows that share a ``seed_field`` value (the same task index on
  two rollouts) get independent starting seeds. Steps inside one window
  that share the key still share permute/scale/shift draws.
- DQN-family and PPO objectives take ``discount`` — a callable
  ``discount(**objective_data) -> [N]`` — instead of five
  ``gamma_*`` scalars. Columns are unpacked as keyword arguments.
  ``boundary_discount`` is the standard ``gamma_step`` × extra lookup
  (``gamma_step`` always multiplies).
- DQN-family and PPO objectives take ``reward`` — a callable
  ``reward(**objective_data) -> [N]`` — instead of ``reward_key`` /
  ``reward_scale`` / ``reward_shift``. Columns are unpacked as
  keyword arguments. ``affine_reward`` is the column affine;
  ``boundary_reward`` applies episode / task scale and shift extras.
- DQN-family and PPO objectives take ``value`` — a callable
  ``value(value=..., **objective_data)`` returning the same shape —
  instead of ``q_scale`` / ``q_shift``. Columns are unpacked as
  keyword arguments. ``affine_value`` is the prediction affine;
  ``boundary_value`` applies episode / task scale and shift extras.
  ``discount=``, ``reward=``, and ``value=`` are required; ``None``
  skips that callable (reward column / Q unchanged, discount ``1``).
- ``objective_data`` is ``dict[str, Tensor]``. Move it with
  ``to_device(data=, device=)``. ``Model.forward`` still returns
  ``predictions`` as a dict of every head. Objective ``__call__`` takes
  the tensor for the head being trained (index with
  ``prediction_key(head=)``). ``Model.head`` no longer takes
  ``batch_size``.
- Aligned with mouse-gym 1.1.0: ``EnvConfig.episodes_per_task`` is
  ``max_task_episodes`` (task-length timeout, ``task_done=2``).
  ``task_done=1`` is ``terminate_task`` (no longer reserved).
  ``DqnObjective`` / ``PpoObjective`` ``gamma_task_terminal`` /
  ``gamma_task_truncated`` docs match. Live-env notebooks pass
  ``max_task_episodes=``.
- Depend on ``huggingface_hub>=1.32.0``.
- ``Model.copy(heads=..., backbone=..., reasoner=...)``: every section
  is required. ``heads=True`` copies every head; ``False`` attaches
  the online heads; a sequence of instances copies only those (a
  policy or behavior head left out is neither run nor
  Polyak-interpolated). At least one section must be copied.
  ``backbone=True`` / ``reasoner=True`` copy those modules; ``False``
  attaches the online module. The copy's ``action_source`` is the
  online one when listed, else the first head. ``Polyak`` interpolates
  only copied sections. ``Polyak.update`` requires a ``tau`` only for
  sections the delayed model copied; omit a shared section (or pass
  ``None`` or ``1``).
- Objectives no longer take a head instance or a prediction-key
  string. The caller indexes ``ModelOutput.predictions`` with
  ``prediction_key(head=)`` and passes that tensor as
  ``predictions=``. DQN-family objectives also take
  ``delayed_predictions=``; ``PpoObjective`` takes
  ``value_predictions=``.
- ``save_model`` writes
  backbone type ``transformer`` with an ``architecture`` field
  (``llama`` / ``qwen3`` / ``hf``). Packed train dispatch is
  ``backbone.uses_packed``, not ``hasattr(model, "layers")``.
- Head classes: ``DiscreteActionValueHead`` is ``MLP``,
  ``DiscreteActionHead`` is ``MLP``.
  Prediction keys are ``action_value`` and ``action``. ``save_model``
  writes head types ``regression`` and ``classification``.
- ``Model(..., action_source=)`` is the ``heads`` dict key
  ``get_action`` reads, not a head instance. ``save_model`` writes
  that same key.
- Public constructors and helpers are keyword-only. Call them by name
  (``Polyak(online=model, delayed=delayed_model)``,
  ``save_model(model=model, path=path)``,
  ``objective(objective_data=..., predictions=..., delayed_predictions=...)``).
  ``nn.Module.forward`` and single-value apply callables
  (``tokenizer(step)``, ``schedule(x)``) stay positional.
- ``Polyak.update`` skips a section whose ``tau`` is ``0`` (no delayed-
  parameter writes). All-zero ``tau`` returns immediately.
- Example notebooks: training is ``01``–``13``; inference is
  ``15_inference.ipynb`` (was ``09``).
- Example notebooks pack with ``Tokenizer`` ``text`` / ``token`` /
  ``image`` fields and look up ids through the backbone ``embed_tokens``
  table. ``examples/02_train_offline_dqn.ipynb`` is the text baseline
  (reward ``{field:g}`` drops a trailing ``.0``).
- Token embeddings live on the backbone. ``Backbone(pretrained=...)``
  loads native ``embed_tokens``; from-scratch stacks take ``vocab_size=``.
  ``IdentityBackbone`` requires ``hidden_dim=`` and ``vocab_size=``.
  ``Model`` takes ``backbone=`` and ``heads=`` (no ``encoder=`` /
  ``embedder=``). ``Polyak.update`` takes a ``tau`` only for copied
  sections; embeddings interpolate with the backbone when it was
  copied.

### Removed
- Convenience ``when`` / ``sample_*`` helpers from
  ``mouse_core.data.conditions`` and the ``mouse_core.data`` public
  exports (``when_group_start``, ``when_reward_nonzero``,
  ``when_episode_done_nonzero``, ``when_step_index_zero``,
  ``when_step_index_zero_or_group_start``, ``full_task_start``,
  ``full_task_end``, ``after_field_ne``). Define predicates inline in
  each notebook / caller. The package keeps only the generic callable
  hooks and ``when_ref`` / ``resolve_when_ref``.
- ``SampleMatch`` and ``SampleBoundary`` for ``DataLoader``
  ``sample_start`` / ``sample_end``. Pass callables
  ``cols → bool ndarray`` (or ``None``); define predicates inline
  (e.g. full-task start/end in each notebook).
- Tokenizer ``when=`` dict keys ``equals`` / ``not_equals`` /
  ``group_start``. Pass a callable ``ctx → bool`` defined by the
  caller.
- ``Tokenizer(group_prefix=)``. Use an ``input_fields`` entry with
  ``when=when_group_start`` (typically a text const). StepTokens /
  packing carry ``group_start_*`` arrays (was ``group_prefix_*``).
- Tokenizer ``skip=`` / ``format_skipped=`` and the separate
  ``when_field`` / ``when_equals`` / ``when_not_equals`` /
  ``when_group_start`` kwargs. Use one ``when=`` callable.
- ``scripts/worker.sh``. The Cursor My Machines worker script lives
  only in ``mouse-experiment`` (``scripts/worker.sh`` there still
  registers sibling ``mouse-core`` / ``mouse-experiment`` /
  ``mouse-gym`` checkouts).
- ``RetraceObjective`` and
  ``examples/12_train_offline_retrace.ipynb``. ``Objective.__call__``
  no longer takes ``behavior_predictions``.
- ``DqnObjective`` parameters ``td_lambda`` and ``watkins``, and
  ``metrics["watkins_greedy_frac"]``. The continuation is ``gate``;
  ``lambda_gate`` builds the λ-return, ``nstep_gate`` the n-step
  return, and ``watkins_gate`` the greedy cut.
- ``LayerwiseMLP``, ``LayerwiseDqnObjective``,
  ``effective_horizon``, ``gamma_from_horizon``,
  ``ModelOutput.hidden_states``, and
  ``examples/04_train_offline_layerwise_dqn.ipynb``.
- Dependency on ``tensordict``.
- ``Recurrence`` and ``Model(recurrence=)``. ``Model.forward`` runs the
  backbone once. ``ModelOutput.passes`` and ``PassOutput`` are gone;
  ``DecodeCache`` holds one ``FlexDecodeSession``.
- ``examples/11_train_offline_recurrent_dqn.ipynb``.
- ``NumericEmbedder``, ``TextEmbedder``, the ``Encoder`` ABC, and
  ``embedder=`` on ``Backbone`` / ``IdentityBackbone``.
  Both backbones look up a single ``embed_tokens`` table.
- Tokenizer modality types ``discrete``, ``fourier``, ``continuous``,
  and ``learnable``. There is no custom / scratch token table.
- ``examples/06_train_offline_numeric_dqn.ipynb``.
- ``Model(encoder=)`` and ``Polyak.update(tau_encoder=)``. Embeddings
  are a backbone concern; ``tau_backbone`` interpolates them.
- ``examples/06_train_offline_text_dqn.ipynb``. Text packing is the
  default in ``02``.
- ``LlamaBackbone`` and ``Qwen3Backbone``. Use ``Backbone``.
- ``MaxNStepDqnObjective`` and
  ``examples/15_train_offline_max_n_step_dqn.ipynb``.
- ``DiscreteActionValueHead``, ``DiscreteActionHead``,
  ``LayerwiseDiscreteActionValueHead``, and ``SwiGLUHead``. Use
  ``MLP`` or ``MLP``.
- ``head=``, ``value_head=``, and ``behavior_head=`` on
  objectives, and ``prediction_key`` / ``predictions_key`` /
  ``value_key`` / ``behavior_key`` stored on them. Pass the
  tensors from ``ModelOutput.predictions``. ``copy(heads=)``
  still takes head instances, not name strings.

### Fixed
- Objective call annotations now preserve each concrete objective's required
  inputs, and ``cross_group_backups`` retains its literal type. Batch and
  latent-generation tuple annotations match their returned values; CI tests
  use the current DataLoader arguments and explicitly check tensor metrics.
- ``DataLoader`` shutdown no longer raises
  ``TypeError: catching classes that do not inherit from BaseException``
  when a loader with ``num_workers > 0`` is still alive at interpreter
  exit. ``__del__`` drains the prefetch queue under its mutex instead of
  catching ``queue.Empty``, which is already cleared once the ``queue``
  module is torn down. Worker joins are skipped once the interpreter is
  finalizing, so ``join`` does not raise ``PythonFinalizationError``
  from ``__del__``.
- ``Model`` calls each head as a module. ``head.forward`` had skipped
  forward and backward hooks, so a hook on the head never saw the
  gradient into the pooled hidden state.
- DQN continuation backups read the gate's ``[N, N]`` matrix in row
  blocks instead of gathering a second square window and a stack of
  full-size cumprod tensors. ``general_gate`` multiplies into one
  matrix instead of stacking every factor.
- Incremental Flex decode drops a captured CUDA graph when a chunk of a
  new shape replaces the query mask tables. Replays after the shape
  changed back used to read the capture-time (stale or freed) tables,
  silently corrupting attention masks mid-generation.
- Gradient checkpointing with ``train_kernel="flex"`` rebinds the
  packed-segment ids during the backward-pass recompute. Any
  ``packed_forward`` between forward and backward (reasoner generation
  passes, gradient accumulation, a second model) used to leak its
  segment layout into the recompute, silently corrupting gradients.
- ``pack_token_batch`` pads ragged float vector objective columns with
  ``-inf`` — the nonexistent-action sentinel objectives exclude —
  instead of ``0``, which silently trained SP / SV toward fabricated
  Q-targets. Ragged integer columns now raise instead of zero-filling.
- ``Datastore.append`` and ``__getitem__`` deep-copy nested values.
  Rows used to alias caller arrays: an env refilling one observation
  buffer in place silently rewrote every stored row, and mutating a
  returned row corrupted the store.
- ``push_to_hub`` raises when splits have different columns instead of
  filling the missing ones with placeholders (``0`` done codes, ``0``
  ints), which baked fabricated values into the pushed parquet.
- ``SpObjective(loss_type="ce")`` excludes ``-inf``-padded actions from
  the student softmax denominator and from label smoothing, matching
  the soft losses. Junk student logits at padded slots no longer affect
  the loss.
- Latent reasoner thoughts are cast to the backbone embed dtype so a
  bf16 ``embed_tokens`` table can host them.
- ``huggingface_hub`` 1.32.0 dropped ``CommitOperationAdd`` from
  ``huggingface_hub.hf_api``. Hub helpers import it from
  ``huggingface_hub`` so ``import mouse_core`` works.
- Incremental Flex decode CUDA-graph capture no longer disables the
  session after one silent miss. Grow steps and eager FlexAttention skip
  capture; a miss is logged and retried once the shape is stable; graphs
  disable only after a repeated hard failure. A successful capture is
  silent (eval builds several sessions and shapes).

### Added
- ``temperature`` (SAC / soft Q-learning ``α``, required, ``>= 0``)
  on ``DqnObjective``.
  ``0`` is hard max-Q; ``> 0`` bootstraps
  from ``α logsumexp(Q / α)``. Same units and meaning as
  ``get_action(temperature=)``.
  ``metrics["entropy"]`` is the in-run mean of ``H[softmax(Q / α)]``
  on online Q when ``α > 0``.
- ``DqnObjective`` takes required ``gate``, the continuation, the same
  way it takes ``reward``, ``value``, and ``discount``. ``gate=None``
  is the one-step target (a zero matrix). A callable
  ``gate(**objective_data, q=q)`` returns ``[N, N]``: row ``t``,
  column ``s`` is the continuation at absolute step ``s`` for the
  return that started at ``t``. The objective then zeros a continuation
  that would leave the run. ``lambda_gate(td_lambda=)`` is the
  λ-return to the end of the run. ``td_lambda=0`` is one-step.
  ``nstep_gate(n=)`` is the n-step return (``n=1`` is one-step).
  ``watkins_gate`` cuts where the taken action is not the online
  argmax. ``general_gate(gates=)`` multiplies those matrices.
  One objective trains one head — call it once
  per head and add the losses to train several horizons.
  ``examples/13_train_offline_n_step_dqn.ipynb`` is the same offline
  loop as ``02`` with three ``MLP``s
  (``nstep_gate(n=1, 3, 5)``), ``copy``
  of every Q head with a shared backbone, and the three losses summed.
- Tokenizer packing spec is a separate object and a separate Hub repo.
  ``save_tokenizer`` / ``load_tokenizer`` persist ``tokenizer.json``
  (fields, ``group_prefix``, ``head_output``, ``objective_fields``,
  ``pretrained`` name). ``push_model_to_hub`` requires ``tokenizer=``
  and ``tokenizer_repo_id=`` (must differ from ``repo_id``) and returns
  ``(model_url, tokenizer_url)``. ``save_model`` writes only the model.
  Formats, skips, and the head-output field cannot be reconstructed from
  the embedder. ``examples/15_inference.ipynb`` calls
  ``load_tokenizer(TOKENIZER_ID)``.
- ``Tokenizer.pack_rows``: tokenize ragged per-sequence rows
  (``list[list[dict]]``, empty entries keep their batch slot) and pack
  them into a ``TokenBatch`` in one call — the decode-path helper the
  online and inference notebooks previously each defined by hand.
  ``prev_grouping_ids`` is a required argument (the last grouping id
  already cached per sequence, or ``None``) so incremental decode with
  ``group_prefix=`` cannot silently re-emit a cached segment's prefix.
  ``examples/03``, ``07``, ``08``, and ``15`` now use it.
- ``train_autocast_dtype`` and ``decode_autocast_dtype`` on transformer
  backbones (``Qwen3Backbone``, ``LlamaBackbone``) and ``load_model``:
  ``torch.bfloat16`` / ``torch.float16`` declares mixed precision per
  path for a fp32 backbone — the packed training forward / cached
  decode run their matmuls in the autocast dtype under
  ``torch.autocast`` while weights, optimizer state, norms, RoPE, and
  the residual stream stay fp32, and ``FlexDecodeSession`` allocates
  its KV pool in the decode autocast dtype (half the fp32 size).
  ``None`` (default) runs that path in the base dtype; the two are
  independent, so bf16 training can pair with exact fp32 eval decode.
  Requires fp32 base weights. Execution choices like the kernels: not
  saved with the model.
- ``train_kernel="reference"``: the masked-SDPA packed-stream kernel
  (O(L^2) memory, any device/dtype) as an explicit choice — previously
  only reachable as the silent ``"varlen"`` fallback. The ground-truth
  implementation the fused kernels are tested against.
- ``Tokenizer`` text fields with no ``input_field=`` are consts
  (no step I/O). ``output_field=`` names the field; ``format=`` is the
  literal string to tokenize (no placeholders; ``{{`` / ``}}`` for a
  literal brace, like every ``format=``). Consts always emit and
  reject ``skip=`` / ``required=False``.
  ``examples/02_train_offline_dqn.ipynb`` uses
  ``output_field="value"`` / ``format="\n"`` as the ``head_output``
  readout.
- ``Tokenizer`` text ``skip=`` requires ``format_skipped=`` (a
  literal string, ``""`` emits no tokens). When the step value matches
  ``skip``, that string is tokenized instead of ``format=``. A
  ``required=False`` field whose value is missing / ``None`` emits
  nothing (``format_skipped=`` does not apply). ``required`` defaults
  to ``True``.
- ``Tokenizer`` ``text`` / ``image`` fields accept optional
  ``max_tokens=``. If the field emits more ids than that, the tokenizer
  raises. Fixed-count types (``token``) reject it.
  ``examples/02_train_offline_dqn.ipynb`` sets
  ``max_tokens=1`` on the const ``value`` readout.
- ``Tokenizer`` rejects duplicate field names across every type
  (``text`` / ``token`` ``output_field`` included), not only named
  modalities.
- ``packed_forward`` (``mouse_core.models.backbone.packed_train``): the one
  uncached training forward for transformer backbones. Tokens are stably
  regrouped into contiguous ``(sequence_ids, grouping_id)`` classes
  (recurring ids attend back and keep one RoPE counter), all decoder
  layers run in that order, and outputs are restored to stream order.
  ``train_kernel`` (required on the backbone, not saved) selects the
  attention kernel over those segments: ``"varlen"`` is FlashAttention
  varlen on CUDA bf16/fp16 and masked SDPA otherwise; ``"padded"`` is
  dense causal SDPA on segments right-padded to ``max_seqlen``; ``"flex"``
  is FlexAttention with a block-sparse mask, compiled on CUDA in every
  dtype and forward-only on CPU.
- ``install_compiled_decoder`` (``mouse_core.models.backbone``) compiles
  the per-layer train decoder body once with ``torch.compile(dynamic=True)``;
  every layer, stream length, group count, and
  ``output_hidden_states=True`` reuse it. On CUDA it also compiles the
  cached-decode layer (attention inside). Idempotent.
- ``backbone.gradient_checkpointing = True`` recomputes each decoder
  layer in backward instead of storing its activations: about a 10x cut
  in activation memory (7.4 GB to 0.8 GB for 28 layers at 4096 tokens)
  for about 1.4x the step time. Off by default; not saved with the model.
- ``bench/`` microbenches (not pytest): ``bench_train.py`` (packed
  ``packed_forward``: forward, forward+backward, full LoRA step,
  tokens/second, peak memory, compile warmup; ``varlen`` / ``flex`` /
  ``padded`` cross-checked), ``bench_inference.py`` (paged FlexAttention)
  ``FlexDecodeSession``: prefill + decode step of ``--step`` new tokens
  per row, tokens/second, peak memory, compile warmup),
  and ``bench_dataloader.py`` (``next_batch`` wait — average and max —
  plus steps/second and tokens/second for the FrozenLake augmenter +
  ``Tokenizer`` pipeline across workers). ``--profile`` prints a
  ``torch.profiler`` CPU/CUDA breakdown plus a ``cProfile`` host stack
  after warmup; ``--profile-trace DIR`` writes Chrome traces. Env step
  rate lives in mouse-gym
  ``bench/bench_env.py``.
- ``ExponentialDecay`` and ``Piecewise`` schedules
  (``from mouse_core import ExponentialDecay, Piecewise``) map
  optimizer step → scalar. DQN uses ``ExponentialDecay`` for
  per-section Polyak τ.
- fp32 LoRA on a frozen bf16 backbone. ``Qwen3Backbone`` / ``LlamaBackbone``
  take ``lora=LoRAConfig(rank=16, alpha=32.0, dropout=0.0)``: every
  ``nn.Linear`` in the backbone becomes a ``LoRALinear``
  (``base(x) + lora_B(lora_A(x)) * alpha / rank``, ``lora_B``
  zero-initialised), the base weights are frozen, and the adapters are
  the backbone's only trainable parameters. They are always fp32: the
  rank-``r`` matmuls run in fp32 on the fp32-cast input and the delta is
  cast back to the base dtype, so updates land in fp32 tensors with no
  master weights. Without ``lora=`` the backbone is fully trainable and
  is built with ``dtype=torch.float32``; every trainable parameter is
  fp32 on either path.
  ``backbone.dtype`` reports the base dtype (``Model`` casts backbone inputs
  to it). ``LoRAConfig`` is saved under ``config["backbone"]["lora"]`` and
  rebuilt by ``load_model``; the model card lists it. Training notebooks
  fine-tune the whole backbone in fp32
  (``dtype=torch.float32``, no ``lora=``).
- ``Tokenizer(group_prefix=)`` is a format string over the raw step
  dict (placeholders need not be ``input_fields``). Those tokens are
  ``__text__`` and ``pack_token_batch`` inserts them at the start of each
  grouping-field segment. Incremental decode passes ``prev_grouping_ids``
  (length ``B``, optional ``None`` entries) so a cached sequence does not
  re-emit the group prefix.
- ``DqnObjective`` and ``LayerwiseDqnObjective`` take ``reward_scale``
  / ``reward_shift`` and ``q_scale`` / ``q_shift`` (defaults ``1`` /
  ``0``). The TD target uses ``reward_scale * r + reward_shift``;
  online and delayed Q both use ``q_scale * Q + q_shift``.
  ``objective_data`` and the prediction tensors are unchanged.
- ``DqnObjective`` and ``LayerwiseDqnObjective`` target is the TD(λ) return
  (``td_lambda``, default ``0.0`` = the one-step target; ``1.0`` = the full
  in-run n-step return). ``watkins=True`` (Watkins's Q(λ)) also cuts the
  trace wherever the taken action is not the online argmax (never oracle
  ``info_q_star``) and reports ``metrics["watkins_greedy_frac"]``, the
  in-run fraction of greedy taken actions. The trace never crosses a run
  break; at episode / task boundaries the corresponding done-code gamma
  multiplies both the bootstrap and the continued return (``0`` ends the
  trace, a non-zero truncation gamma carries it through discounted).
  Computed with a parallel scan on the device (no per-step host syncs).
- Heads are always fp32: ``DqnObjective`` / ``LayerwiseDqnObjective`` reject
  non-fp32 ``action_value``.
- Explicit head-output tokens. Exactly one tokenizer input field (numeric or
  text) must set ``head_output: True``; the tokens it emits are the step's
  **head-output tokens** — the positions the heads read Q / action outputs
  from. Every step must emit at least one (the head-output field must never
  be skipped), and a step may emit several (e.g. a multi-token text
  field). ``StepTokens`` carries a
  per-token ``head_output_mask``; ``TokenBatch.head_output_indices`` lists all
  ``P >= N`` head-output tokens with a parallel ``head_output_steps`` row→step
  map, and ``pack_token_batch`` stamps a ``head_output_count`` column into
  ``objective_data`` so head rows and step fields can never misalign.
  Training predictions are flat ``[P, ...]`` (one row per head-output token);
  ``DqnObjective`` and ``LayerwiseDqnObjective`` train every head-output row
  of step ``i`` toward the same TD target and bootstrap from step ``i+1``'s
  last head-output row. Cached decode pools each step's last head-output
  token. A ``text`` head-output field is tokenized as its own run so its
  token boundaries are exact.
- ``NumericEmbedder`` adds a learnable type vector to every token's content
  embedding (discrete lookup, Fourier features, image ids, and learnable
  slots). Every embedder modality spec must set ``positions`` (max tokens it
  emits per step; no default): the modality owns a type table of shape
  ``[positions, D]`` and token ``t`` receives row ``positions[t]``, so the
  tokens of a multi-token modality (``continuous`` coordinates, ``learnable``
  slots, ``image`` patches) each get their own type vector instead of sharing
  one. ``positions`` must be ``>= dim`` (continuous) / ``>= tokens``
  (learnable); the embedder raises if a step emits more tokens of a modality
  than declared. ``NumericEmbedder.tokens_per_step`` is the sum of the
  declared ``positions``. Init uses that modality's ``std``.
- ``StepTokens`` / ``TokenBatch`` carry ``positions`` (``[T]`` / ``[L]``
  int64): each token's 0-based index among its modality's tokens within its
  step. Both tokenizers emit it (text runs of the same modality keep
  counting across the step) and ``TokenBatch.to_tensors`` exposes it.
- Coconut-style latent reasoning. ``LatentReasoner(hidden_dim=, num_thoughts=)``
  is an optional fourth model section (``Model(reasoner=...)``, saved and
  loaded with the checkpoint): a LayerNorm + Linear adapter that maps the
  backbone's output hidden state at the previous position to the input
  embedding of the next latent thought. ``Model.forward(batch, reasoning=...)``
  (training only) takes a ``[B]`` array of per-sequence burst step indices
  (``-1`` skips a row), generates ``num_thoughts`` thought embeddings per
  burst on the autograd tape, and inserts them immediately before the burst
  step's first head-output token, so the Q readout and all later same-run
  tokens attend to them and TD errors backpropagate through the latent chain.
  Generation costs ``num_thoughts + 1`` backbone passes per batch.
  ``sample_reasoning_splits(batch, generator)`` picks one burst step per
  sequence, uniform over steps whose next step shares the grouping.
  The delayed model runs the same ``reasoning=`` bursts through its own
  delayed reasoner.
- Learnable modalities accept an explicit name: ``field=`` on the embedder
  spec and ``output_field=`` on the tokenizer spec (they must match).
  Unnamed learnables keep the ``__learnable_<i>`` auto-name.
- ``examples/10_train_offline_reasoning_dqn.ipynb``: same offline DQN loop
  as ``02``, with a trailing ``learnable`` action-prompt token named
  ``value`` on every step (flagged ``head_output: True``; Q is read from it)
  and per-batch latent reasoning bursts via ``LatentReasoner`` +
  ``sample_reasoning_splits``.
- Recurrent-depth backbone passes as a model section:
  ``Model(recurrence=Recurrence(hidden_dim=, num_passes=))`` (saved and
  loaded with the checkpoint). Every forward runs the backbone
  ``num_passes`` times; pass ``k`` reads
  ``encodings + proj(RMSNorm(pass_{k-1}.last_hidden_state))``. The
  adapter normalizes the recycled residual stream (on a pretrained
  backbone it is orders of magnitude larger than the encoder embeddings
  and compounds to ~1e5 after one raw recycle), re-injects the original
  encodings every pass, and starts with a zero projection so at
  construction every pass equals a plain forward. ``ModelOutput.passes``
  holds each pass's ``last_hidden_state`` / ``predictions`` (the top-level
  fields are the final pass) so a training loop can run the delayed heads
  and the objective per pass and average the losses. Cached decode keeps
  one KV session per pass, so a recurrent model is evaluated with the
  recurrence it trained with. An alternative to ``LatentReasoner``; a
  model has one or the other.
- ``DecodeCache``: the object carried between ``use_cache=True`` calls
  (``out.cache``), one ``FlexDecodeSession`` per backbone pass, with
  ``reset_rows(rows)`` applying to every pass.
- ``examples/11_train_offline_recurrent_dqn.ipynb``: same offline DQN loop
  as ``02``, with a ``Recurrence`` section and the TD loss averaged over
  ``out.passes``.
- ``AdamW.zero_grad`` accepts ``set_to_none`` (default ``True``), matching
  ``torch.optim.Optimizer.zero_grad``.
- ``mouse_core.AdamW``: ``torch.optim.AdamW`` over the trainable
  parameters with the project defaults (``betas=(0.9, 0.95)``, ``fused``
  on CUDA). Every trainable parameter is fp32 (heads, encoder, reasoner /
  recurrence, LoRA adapters), so it steps them in place; it raises on a
  trainable non-fp32 parameter, whose sub-ULP updates would round away.
  Exposes ``state_dict()`` / ``load_state_dict()``.
- Delayed DQN is a ``Model`` from ``Model.copy()``, interpolated
  with ``Polyak(online, delayed)``. The delayed model is a frozen copy of
  the online model: every trainable parameter gets its own copy and every
  frozen parameter (the bf16 base weights of a LoRA backbone) is shared by
  reference, so a delayed LoRA backbone costs one extra copy of the
  adapters, not of the base (a fully trainable fp32 backbone is copied
  whole). It runs on the same ``TokenBatch`` as the online model
  (``delayed(inputs)``, same ``reasoning=`` as the online forward; a
  recurrent model's ``delayed_out.passes`` pair up with ``out.passes``).
  ``polyak.update(tau_heads=..., tau_encoder=..., tau_backbone=...)``
  takes this step's factor for every section (all three required; the
  reasoner / recurrence section follows ``tau_backbone``): ``0`` keeps it
  frozen, ``1`` copies the online weights. ``Model.forward`` returns a
  ``ModelOutput`` with ``predictions``, ``last_hidden_state``,
  ``head_output_indices``, ``hidden_states``, ``passes``, and ``cache``.
  ``Polyak`` matches parameters by name and lerps in place in fp32:
  shared frozen parameters are skipped, and ``Polyak`` rejects a non-fp32
  parameter it would have to interpolate, so a small ``tau`` is never
  rounded away and no fp32 shadows are kept.
- ``examples/05_train_offline_sv.ipynb``: offline supervised-value training
  (``SvObjective`` regresses ``action_value`` onto ``info_q_star``). The action
  permute spec sets ``input_vector_field`` / ``output_vector_field`` to
  ``info_q_star`` so the vector stays aligned with remapped action ids.
- ``examples/09_train_offline_sp.ipynb``: offline supervised-policy training
  (``SpObjective`` CE onto a random argmax of ``info_q_star`` with
  ``DiscreteActionHead``). Same action vector-field permute as SV.
- ``StepTokens``: tokenizer output for one step (token arrays + scalar
  ``grouping_id`` + ``objective_fields``). ``pack_token_batch(...)`` builds a
  ``TokenBatch`` from many steps (assigns ``sequence_ids``, expands
  ``grouping_ids``, computes ``head_output_indices``).
- ``Augmenter.reseed()`` advances the draw generation so every ``seed_field``
  key gets a new permute/scale/shift set (stable within a generation).
  ``compose(...).reseed()`` forwards to stages that define ``reseed``;
  ``DataLoader`` calls ``transform.reseed()`` once at the start of each batch
  fetch.
- Train includes the augmenter (``compose(augmenter, tokenizer)``);
  eval is the tokenizer alone so the model sees raw values and chosen
  actions mean the same thing to the env.
- Required ``input_field`` on each ``Augmenter`` field spec.
  Omitted ``output_field`` defaults to ``input_field``; a different name writes
  the output and leaves the input. The tokenizer keeps only the fields it
  reads (``input_fields`` / ``objective_fields`` / ``grouping_field``).
- Tokenizer ``input_fields=`` use ``input_field`` (omitted ``output_field``
  defaults to the input name; output name is the modality the embedder aligns
  on).
  Embedder modalities still use ``field=`` (modality name). Learnable numeric
  embedder modalities remain field-free.
- Separate tokenizer vs embedder modality spec types
  (``TokenizerModalitySpec`` vs ``NumericEmbedderModalitySpec``). Packing knobs
  (``skip``, ``required``) stay on the tokenizer; ``vocab_size`` / ``std`` stay on
  embedders. Alignment is by modality **name** (tokenizer ``output_field`` /
  embedder ``field``), not list order.
- ``StepTokens`` / ``TokenBatch`` ``modality_names`` + ``modality_map`` (name →
  type/dim). Per-token ``modality_ids`` index the name table; type/kind is looked
  up from the map (no per-token ``kinds`` array).
- Tokenizer ``objective_fields=`` is a list of ``{input_field}`` dicts
  (optional ``output_field``) copied into ``StepTokens.objective_fields`` /
  ``objective_data`` (input fields are not auto-copied).
- Required ``grouping_field`` on ``StepTokens`` / ``TokenBatch`` and
  ``Tokenizer``. It names the step key used for attention isolation
  (typically ``task_index``). Int coercion happens when packing
  ``TokenBatch.grouping_ids``.
- Objectives (DQN / n-step / layerwise / episode-task / PPO /
  GRPO) take required ``grouping_field: str | None``. Pass a column
  (typically ``task_index``) or ``None`` to skip grouping isolation.
  Omitting the argument raises — it does not silently train across
  task boundaries.

### Changed
- ``grouping_field`` is required on every TD / PPO / GRPO objective.
  There is no default: pass a column or ``None``. Omitting it is a
  ``TypeError``, not a silent cross-task pair leak.
- ``get_action`` reads the value head at the last **valid** head-output
  token of each decode row. Pass the ``ModelOutput`` from
  ``forward(..., use_cache=True)``: ``head_output_valid`` marks real
  last-head-output slots (not left-padded idle columns, not tokens
  after the head-output field). A scores ``TokenBatch`` still uses the
  last step axis. Empty decode rows raise instead of acting on pad.
- ``DiscreteActionHead`` always stores as ``action``. It no longer
  inherits ``SwiGLUHead``'s rename-from-``action_head`` behavior (that
  would store the policy logits under ``action_value`` when
  ``action_head="action_value"``). Pass ``action_head="action"`` or the
  dict form.
- LoRA adapts every ``nn.Linear`` in the backbone (attention and MLP
  projections on Llama / Qwen3). ``LoRAConfig.targets`` is gone — there
  is no named subset.
- Train kernels are strict; there are no fallbacks between kernels.
  ``train_kernel="varlen"`` always means the flash varlen kernel and
  requires CUDA with bf16/fp16 q/k/v (a bf16/fp16 backbone or fp32
  weights with ``train_autocast_dtype``); anything else raises ``ValueError``
  instead of silently running the masked-SDPA reference (that fallback,
  and its warning, are gone — ask for ``"reference"`` explicitly).
- Mixed precision is declared at construction, never inferred:
  ``packed_forward`` and ``FlexDecodeSession.forward`` raise
  ``RuntimeError`` when called inside an ambient ``torch.autocast``
  region. Under a declared autocast dtype the q/k projections are cast
  back to it after the fp32 RoPE, so every kernel runs attention in the
  declared compute dtype.
- DQN discounts have no defaults. ``DqnObjective`` and
  ``LayerwiseDqnObjective`` require all five ``gamma_*`` values
  (layerwise also requires every ``gamma_*_start``). PPO discounts
  are unchanged.
- Example notebooks train and infer in fp32: training builds
  ``Qwen3Backbone`` with ``dtype=torch.float32`` and no LoRA;
  ``15_inference.ipynb`` loads with ``dtype=torch.float32``.
- ``Model`` does not whitelist or special-case head names. Dict keys
  are caller-chosen; ``action_head`` names the head ``get_action``
  reads.
- DQN example notebooks set ``POLYAK_TAU_HEADS = 0.0001``,
  ``POLYAK_TAU_ENCODER = 0.01``, and ``POLYAK_TAU_BACKBONE = 0.01``.
- Step-backed ``Tokenizer`` text ``format=`` interpolates ``{field}``
  (optional spec, e.g. ``{field:.0f}``). The placeholder is no longer
  the field's ``output_field`` name.
- ``NumericTokenizer`` and ``TextTokenizer`` are one ``Tokenizer``
  (``TokenizerModalitySpec``). ``text`` / ``token`` fields share the
  ``__text__`` stream; ``discrete`` / ``fourier`` / ``continuous`` /
  ``image`` / ``learnable`` use ``output_field`` as the modality name
  (image no longer collapses to ``__vision__``). ``group_prefix=``,
  ``tokenizer=`` / ``pretrained=``, and ``image_tokenizer=`` live on
  that class. ``TextEmbedder`` looks up ``embed_tokens`` for
  ``__text__`` and any ``type="image"`` modality.
- ``Tokenizer`` tokenizes each ``input_fields`` entry as its own
  run (no whole-step ``format=``). Step-backed ``text`` fields
  require ``format=`` with exactly one placeholder ``{field}``.
  Const text fields take ``output_field=`` and a
  literal ``format=`` (no placeholders). Fields emit in list order,
  including ``learnable``. ``examples/06_train_offline_text_dqn.ipynb``
  uses a per-field ``format=`` and a const ``value`` readout
  (``head_output: True``); ``TextEmbedder`` has no ``learnable=``
  table.
- ``DataLoader`` requires ``num_workers`` (no default). ``0`` is
  in-process; ``> 0`` still needs free-threaded CPython. Offline
  notebooks that omitted it now pass ``num_workers=0``.
- ``get_action`` requires ``temperature=`` and rejects flat training
  outputs with more than one row. Use cached-decode ``[B, S, A]``.
- ``sp_js`` multiplies the mean JS by ``T²``, matching its docstring
  and standard distillation scaling.
- ``LayerwiseDqnObjective`` with ``num_backbone_layers=1`` requires
  matching start and deep gammas (layer 0 is both endpoints).
- ``TextEmbedder`` Hub load (``_load_embed_tokens``) uses the same
  ``_quiet_transformers_load`` wrapper as the backbone, so
  ``lm_head.weight | UNEXPECTED`` is not printed when copying
  ``embed_tokens`` from a causal-LM checkpoint.
- Cached-decode ``mask_mod`` is a pair of module-level functions
  (``_logical_mask_mod`` / ``_physical_mask_mod``) that read a holder
  dict. Every ``FlexDecodeSession`` uses the same function object so
  Dynamo does not recompile on a new ``__code__`` id. ``flex_block_mask``
  compiles ``create_block_mask`` with ``dynamic=True`` so ``(Q_LEN,
  KV_LEN)`` changes reuse one graph.
- ``FlexDecodeSession.close`` / ``DecodeCache.close`` unmap the VMM K/V
  stores and drop the CUDA graph. Call ``cache.close()`` when a rollout
  ends; ``__del__`` is too late if a captured graph still holds views.
- On CUDA, the paged KV pool (``FlexDecodeSession``) grows by mapping more
  physical pages under a reserved virtual address instead of allocating a
  new tensor and copying. Existing K/V stay in place; the pool grows to
  the pages actually needed rather than doubling. CPU still reallocates.
- ``LoRALinear`` runs ``y = W x + scale · B(A(x_fp32))`` as one function
  (casts inside the graph). Packed train and cached decode share it. On
  CUDA it is ``torch.compile``d into a single op; inside an already-compiled
  decoder body the eager math is inlined so Inductor fuses it into the
  parent graph.
- ``FlexDecodeSession`` compiles each decode layer (attention inside) on
  CUDA, with a graph break after the KV scatter so FlexAttention sees the
  write. A repeated incremental ``[B, S]`` (whatever ``S`` the caller
  keeps sending) is CUDA-graphed as one eager stack replay so that shape
  is not ``n_layers`` Python launches. Page-table growth, mask build, and
  address setup stay eager; one-off prefills and rebuilds stay
  compiled-but-not-graphed.
- ``Model`` constructor arguments are all required: ``encoder``,
  ``backbone``, ``heads``, ``action_head``, ``reasoner``, and
  ``recurrence``. Pass ``None`` for an unused reasoner or recurrence.
  ``action_head`` is no longer inferred when omitted.
- Training notebooks and the model-card ``load_model`` snippet use
  ``train_kernel="flex"`` (``decode_kernel`` was already ``"flex"``).
- ``DataLoader`` batches are numbered ``k = 0, 1, 2, ...`` in
  ``next_batch`` order, and batch ``k`` is a pure function of ``(seed, k,
  store snapshot)``: windows are sampled from ``SeedSequence(seed,
  spawn_key=(k,))`` and the transform is reseeded with
  ``reseed(generation=k)``. Workers claim indices from a shared counter,
  tag their results, and the consumer returns them in index order, so
  ``num_workers`` changes throughput but never the stream (``num_workers=0``
  and ``num_workers=4`` yield identical batches for the same ``seed``).
  ``refresh()`` resumes numbering at the next batch the consumer has not
  received. ``seed=None`` draws the loader's entropy once at construction.
  Previously each worker had its own RNG stream and batches arrived in
  thread-scheduling order, so multi-worker runs were not reproducible even
  with ``seed`` set.
- ``Augmenter.reseed(generation=None)`` replaces ``reseed(seed=None)``.
  ``generation=None`` advances the shared counter and pins it on the
  calling thread (as before); ``generation=k`` pins ``k`` on the calling
  thread without touching the counter — this is what ``DataLoader`` calls
  with the batch index. The draw cache is per thread and dropped by that
  thread's ``reseed``; a reseed on one worker no longer evicts another
  worker's draws. ``compose(...).reseed(generation=None)`` forwards the same
  argument. The old ``seed=`` form (replace base seed, reset counter) is
  gone.
- Dependency floors raised to current PyPI latest: ``torch>=2.14.0``,
  ``numpy>=2.5.3``, ``transformers>=5.17.0``, ``tokenizers>=0.23.2``,
  ``tensordict>=0.14.2``, ``huggingface_hub>=1.31.0``, ``pyright>=1.1.414``,
  ``build>=1.6.1``.
- Cached decode (``FlexDecodeSession``, behind ``Model.forward(...,
  use_cache=True)``) stores K/V in a **paged pool** shared by the whole
  batch instead of one ``[B, kv_heads, capacity, head_dim]`` buffer sized
  to the longest row. Each sequence owns ``ceil(len / 128)`` 128-token
  pages through a page table; the FlexAttention block mask is built in
  logical coordinates and its block indices remapped through the table,
  so the kernel only visits the pages a row owns. The pool starts at one
  page per row and doubles when it runs out; ``reset_rows`` returns a
  row's pages to the pool. ``session.pages_in_use`` / ``session.n_pages``
  report the footprint. Measured on an RTX 3090 Ti (Qwen3-0.6B shape,
  bf16, one new token per row per step): decode latency is unchanged
  (28-30 ms/step, launch-bound) while the cache shrinks from 3.6 GB to
  0.9 GB at ``B=4`` with one 4096-token row, from 14.3 GB to 0.9 GB at
  ``B=16``, and ``B=64`` with a 2048-token row now runs (1.8 GB) where
  the dense buffer needed 14 GB and failed. Results match the dense
  cache to fp32 precision (1e-6) and bf16 differences are at the bf16
  noise floor; page bookkeeping is host-side (no device sync per step)
  and adds about 0.1 ms/step.
- ``Backbone.decode_session(batch_size)`` and ``FlexDecodeSession(model,
  batch_size)`` no longer take ``capacity``; the pool sizes itself.
- FlexAttention is compiled on CUDA in every dtype, not only bf16/fp16.
  fp32 cached decode previously ran the eager kernel, which materializes
  the score matrix; on an RTX 3090 Ti (Qwen3-0.6B shape, 28 layers) a
  decode step drops from 358-554 ms to 29-71 ms and peak memory from
  5-17 GB to 3-6 GB, still exact fp32. With
  ``torch.set_float32_matmul_precision("high")`` (TF32) it is 27 ms/step
  in every batch shape, the same as bf16. The eager kernel is used when
  Inductor rejects a shape (e.g. ``head_dim < 16``). The same switch makes
  ``packed_forward(train_kernel="flex")`` on an fp32 backbone a
  compiled block-sparse kernel outside the compiled decoder body too, so
  ``"flex"`` is the kernel for full fp32 fine-tuning: with TF32 and the
  compiled body, 8 layers at 4096 tokens take 136 ms fwd+bwd and 3.5 GB
  against 357 ms and 14.9 GB for the masked-SDPA reference. ``"varlen"``
  on an fp32 CUDA backbone still runs that reference and now warns once
  with this recommendation.
- ``Qwen3Backbone``, ``LlamaBackbone`` and ``load_model`` take three
  required keyword arguments that describe how the model runs on the
  current machine rather than what it is, so none is stored in the
  checkpoint: ``train_kernel`` (``"varlen"`` / ``"padded"`` / ``"flex"``;
  also the required ``packed_forward`` argument) for the uncached forward,
  ``decode_kernel`` (``"flex"``: paged FlexAttention, the only kernel that
  reads K/V through a page table; explicit so a second one can be added
  without changing call sites) for cached decode, and ``dtype`` for the
  base weights (``torch.float32`` to fine-tune them,
  ``preferred_dtype(device)`` for a frozen LoRA base or inference;
  ``load_model`` casts the saved weights into it). The kernels can be
  reassigned at any time (``backbone.train_kernel = "flex"``); the
  ``Backbone.decode_kernel`` attribute is what ``decode_session`` runs.
- Transformer backbones train through ``packed_forward`` on every device.
  The CPU / fp32 route no longer goes through the HuggingFace
  ``model.forward`` with a dense additive mask; it runs the same decoder
  body as CUDA with a boolean block-causal SDPA mask. Consequently the
  per-layer ``hidden_states`` a layerwise head sees on CPU are now every
  layer's output before the final norm (the CUDA and cached-decode
  contract); HuggingFace's tuple replaced the last one with the normed
  output. ``Backbone.forward`` (rectangular ``[B, T, D]``) is unchanged
  and still serves non-transformer backbones.
- ``packed_forward`` raises for ``use_sliding_window=True`` configs
  instead of silently running full causal attention, matching
  ``FlexDecodeSession``. Unsupported configurations and kernel errors
  raise; there is no catch-and-retry onto another attention kernel.
- ``LlamaBackbone`` and ``Qwen3Backbone`` keep the transformer's final
  RMSNorm instead of replacing it with ``nn.Identity``; ``pretrained=``
  loads its ``norm.weight`` alongside the layers, and the backbone output
  is the normalized residual stream. The heads keep their own input
  its own input ``RMSNorm`` on top of it. Backbone state dicts gain
  a ``norm.weight`` tensor, so checkpoints saved before this change no
  longer load.
- ``Model.to`` and ``Backbone.to`` move devices only and raise
  ``TypeError`` on any dtype (``to(dtype)``, ``to(device, dtype)``,
  ``to(tensor)``, ``.half()``, ``.bfloat16()``, ``.double()``,
  ``.float()``). The backbone base dtype is the constructor ``dtype``
  argument; every other section — LoRA adapters, encoder, reasoner,
  recurrence, heads — is float32 (previously ``Model.to(dtype=)`` cast the
  base and forced the rest back to fp32). The encoder output and adapter
  outputs are cast to the backbone dtype at the backbone boundary; the
  backbone output is cast to fp32 for the heads, ``LatentReasoner``, and
  ``Recurrence``.
- Every training example ends a step with a trailing ``learnable`` token
  named ``value``, flagged ``head_output: True``. Q / action outputs are
  read from that token. ``examples/15_inference.ipynb`` reconstructs the
  named learnable when building the eval tokenizer.
- ``TextTokenizer`` accepts ``type: "learnable"`` (no ``input_field=``;
  optional ``output_field=`` / ``tokens=``). Learnable tokens are appended
  after the rendered step format. ``TextEmbedder`` looks up pretrained
  ``embed_tokens`` for ``__text__`` / ``__vision__`` ids and optional
  ``learnable=`` scratch tables (same ``field`` / ``tokens`` / ``std`` /
  ``positions`` knobs as ``NumericEmbedder``). It no longer takes
  ``format=`` or per-field text ``modalities=`` — step templates and field
  packing live on ``TextTokenizer`` only. Saved text encoder configs store
  ``hidden_dim`` / ``pretrained`` / ``vocab_size`` / ``padding_idx`` /
  ``learnable``.
- ``NumericEmbedder`` Fourier input range is set per modality: every
  ``fourier`` / ``continuous`` spec must pass ``fourier_min`` and
  ``fourier_max`` (no default). Each field owns its own
  ``StaticFourierFeatures`` bank. The embedder-wide ``fourier_min=`` /
  ``fourier_max=`` kwargs are gone; ``NumericEmbedder(fourier_min=...)`` is
  a ``TypeError`` and the saved encoder config no longer carries top-level
  ``fourier_min`` / ``fourier_max``.
- ``NumericEmbedder`` embedding init scale is set per modality only: every
  modality spec must pass ``std`` (content table / Fourier features and the
  type vector for that modality all use it) and construction raises
  ``ValueError`` when it is missing. The embedder-wide ``std=`` kwarg (and its
  ``0.02`` default) is gone; ``NumericEmbedder(std=...)`` is a ``TypeError``
  and the saved encoder config no longer carries a top-level ``std``.
- Readout tokens are ``head_output`` tokens: tokenizer flag
  ``head_output: True``, ``StepTokens.head_output_mask``,
  ``TokenBatch.head_output_indices`` / ``head_output_steps``, and
  ``objective_data["head_output_count"]``. The unreleased ``prediction*``
  names are gone. Head-emitted tensors stay ``predictions``.
- ``Model.head(h=...)`` takes one pooled tensor. Pooled head input is
  last-layer ``[N, D]``, or stacked layers ``[N, L, D]`` when a
  layerwise Q head is enabled. ``h_layers`` and ``model.h`` are removed.
- ``Model.forward`` returns a ``ModelOutput`` with ``predictions``,
  ``last_hidden_state`` (last-layer backbone output, on the autograd
  tape), ``head_output_indices``, ``hidden_states``, per-pass
  ``passes``, and ``cache`` (a ``DecodeCache``). ``Model`` always has an
  encoder and a backbone; the delayed model is a full copy that runs on
  the ``TokenBatch``. Recurrent depth is the ``Recurrence`` section (replacing the
  ``encodings=`` training-loop pattern and ``hidden=``). Cached decode
  passes ``out.cache`` back as ``cache=``.
- ``Encoder.pool_step_reprs`` is removed; ``Model`` pools head-output
  tokens itself.
- ``DataLoader.next_batch()`` and ``pack_token_batch(...)`` return
  ``(inputs, objective_data)``. ``inputs`` is the ``TokenBatch``;
  ``objective_data`` is a CPU ``TokenBatch`` of tokenizer
  ``objective_fields`` (plus ``sequence_ids`` and the grouping column).
  ``Model.forward`` / embedders take ``TokenBatch`` only and return
  a ``ModelOutput``. Move ``objective_data`` onto the
  model device before the objective.
- DQN target Q is no longer inside ``Model`` or the action-value heads.
  ``DqnObjective`` / ``LayerwiseDqnObjective`` no longer take ``tau``.
  After ``optimizer.step()``, call ``polyak.update(tau_heads=...,
  tau_encoder=..., tau_backbone=...)``.
  ``DqnObjective`` / ``LayerwiseDqnObjective`` take
  ``(objective_data, predictions, delayed_predictions)`` — delayed Q is
  ``delayed_predictions["action_value"]`` (or ``action_value_layerwise``)
  from the delayed model.
  ``BaseHeadWithTarget`` is removed; ``DiscreteActionValueHead`` is a
  ``SwiGLUHead``.
- Example notebooks are short usage docs, not full experiments. Training
  notebooks no longer build a held-out ``GroupEnv`` or call ``run_eval``;
  score a saved checkpoint in ``examples/15_inference.ipynb``. Default
  cycle / step / env budgets are documentation-scale. Full runs belong in
  [mouse-experiment](https://github.com/micahr234/mouse-experiment).
- ``SpObjective`` hard ``"ce"`` (``sp_ce``) samples uniformly among tied
  argmax actions instead of always taking the lowest index.
- Transition objectives (DQN / layerwise DQN / PPO / GRPO) treat a **run** as
  matching ``sequence_ids`` and ``grouping_id``. Neighbor reads that would leave
  that run are multiplied by ``0`` (weighted mean; all-zero weights → loss
  ``0``) instead of dropping pairs and raising when none remain. Episode resets
  inside a run still train. SP / SV stay same-row.
- Tokenizer ``input_fields=`` and ``objective_fields=`` use
  ``input_field`` dicts (optional ``output_field``; no ``field=`` / string
  keep-list). Omitted ``output_field`` defaults to ``input_field`` on
  Augmenter and tokenizer specs (same for augmenter
  ``output_vector_field``).
- Example tokenizer ``objective_fields=`` keep-lists match what each
  objective reads: SV is ``info_q_star``; SP is ``episode_done`` +
  ``info_q_star``; GRPO is ``action`` / ``old_log_prob`` / ``advantage``;
  inference copies none. DQN and PPO keep-lists are unchanged.
- Numeric example embedders / tokenizer ``input_fields=`` no longer include
  ``task_done``. It stays on the objective keep-list where DQN / PPO read it.
- ``SpObjective`` takes ``mask_key`` (default ``"episode_done"``) and drops
  rows where that column is True or any nonzero number. With mouse-gym
  ``episode_done`` that skips both terminated (``1``) and truncated (``2``)
  steps — the episode is over, so there is no next action to imitate. Pass
  ``mask_key=None`` to disable.
- Discrete ``Augmenter`` field specs take optional ``input_vector_field``
  (name or list) for id-indexed vectors such as ``info_q_star``. Those
  vectors share the spec's permutation (inverse-permuted along the last
  axis). Omitted ``output_vector_field`` defaults to the input name.
  ``input_field`` is always remapped as ids; vector layout is not inferred
  from array shape. Offline example notebooks that use ``Augmenter``
  (``02``, ``04``, ``05``, ``06``, ``10``) set ``input_vector_field`` on
  the action permute spec.
- Dict→dict pipeline stages take ``fields=`` as a list of
  ``{input_field}`` dicts (optional ``output_field``); tokenizer takes
  ``input_fields=`` and embedder keeps ``modalities=``. ``Augmenter(fields=...)`` (was ``modalities=``);
  ``SequenceAugmentFieldSpec`` (was ``SequenceAugmentModalitySpec``).
- Depend on ``tokenizers>=0.23.1`` (free-threaded wheels; no upper bound)
  and ``transformers>=5.16.1`` (PyPI; allows that tokenizers range). Other
  dependency floors raised to current PyPI latest (``torch>=2.13.0``,
  ``numpy>=2.5.2``, ``tensordict>=0.14.0``, ``datasets>=5.0.1``,
  ``huggingface_hub>=1.29.0``, ``matplotlib>=3.11.1``, ``twine>=7.0.0``,
  ``setuptools>=84.0.0``, ``build>=1.6.0``). ``PYTHON_GIL=0`` stays because
  Triton still re-enables the GIL on import.
- Numeric example notebooks use ``DataLoader`` prefetch workers (default
  ``num_workers=1``) instead of pinning ``0``. The text DQN example stays at
  ``0``. ``09_train_offline_sp`` logs train/eval ``argmax(Q*)`` agreement
  each cycle.
- Aligned with mouse-gym 1.0.0: step field ``done`` is replaced by
  ``episode_done`` and ``task_done`` (each ``0``/``1``/``2``). The last
  episode of a task emits both. ``DqnObjective``, ``LayerwiseDqnObjective``,
  and ``PpoObjective`` take ``episode_done_key`` / ``task_done_key`` (no
  ``done_key``). The bootstrap is ``episode_gamma * task_gamma * V``
  (``task_done == 0`` uses task factor ``1.0``). Example notebooks embed
  ``episode_done`` as a discrete modality (``vocab_size=3``); ``task_done`` is a
  tokenizer ``objective_fields`` column for the objective and is not a transformer
  input. The ``examples`` extra tracks ``mouse-gym`` ``main`` on GitHub.
- ``task_done`` stays in tokenizer ``objective_fields`` so TD / PPO / GRPO can read
  it, but it is not a tokenizer input field or embedder modality and is not passed
  into the transformer. ``episode_done`` remains a discrete input field / modality.
- Tokenizer ``modalities=`` renamed to ``input_fields=`` (transformer tokens).
  Tokenizer ``step_fields=`` and ``StepTokens`` / ``TokenBatch`` ``.step_fields``
  renamed to ``objective_fields=`` / ``.objective_fields`` (loss columns).
  Embedder ``modalities=`` is unchanged.
- Aligned with the post-1.0.0 mouse-gym seed: ``EnvConfig.seed`` (one draw
  per task, passed to ``reset(seed=...)`` only at task start). Example
  notebooks still use Procedural FrozenLake ``map_seed`` plus
  ``task_reset_options={"regenerate_map": True}`` so each task is a new map.
- ``examples/01_collect_dataset.ipynb`` ramps ``oracle_prob`` by
  ``episode_index`` within each task: episode 0 is always random; a per-task
  ``end_p ~ Uniform(0, ORACLE_PROB_END_MAX)`` is the last-episode probability.
- ``examples/02_train_offline.ipynb`` renamed to
  ``examples/02_train_offline_dqn.ipynb``.
- ``examples/03_train_online.ipynb`` renamed to
  ``examples/03_train_online_dqn.ipynb``.
- ``examples/06_train_offline_text.ipynb`` renamed to
  ``examples/06_train_offline_text_dqn.ipynb``.
- Per-step data pipeline under ``mouse_core.data`` (compose on raw steps, then
  pack, then embed): ``augmenter → tokenizer → pack → embedder``.
  * ``compose(*stages)`` — thread a step through callables; ``reseed()`` forwards
  * ``Augmenter`` — ``dict → dict`` (``fields=`` specs with ``input_field`` /
    ``output_field``; required ``seed_field=``; draws keyed by that id within a
    ``reseed`` generation; usable in train and eval)
  * ``NumericTokenizer`` / ``TextTokenizer`` — ``dict → StepTokens`` (one step;
    ``input_field`` on input and objective specs, optional ``output_field``;
    require ``grouping_field=``)
  * ``pack_token_batch(...)`` — join per-step ``StepTokens`` into a ``TokenBatch``
    (optional ``batch_size=`` for empty decode rows; steps must share
    ``grouping_field``)
  Construct tokenizers with the data pipeline; construct embedders separately.
  Tokenizer vs embedder modality configs may differ (e.g. packing ``skip`` vs
  embedder ``vocab_size`` / ``std``) so long as shared names agree on type.
- ``DataLoader(transform=...)``: required ``dict → StepTokens`` callable; loader
  samples windows, maps ``transform`` per step, and packs into a ``TokenBatch``.
  Optional ``index_field=`` stamps absolute store offsets under a caller-chosen
  key (never a hardcoded field name).
- Payload fields ``modality_ids`` / ``ids`` / ``values`` (was ``token_types`` /
  ``token_ids`` / ``scalars``). Tokenizer emits discrete ids or continuous
  values; embedder maps them. Token type comes from ``modality_map`` by name.
- ``TokenBatch.objective_fields`` (was ``col_values``, then ``step_fields``):
  step-level objective columns ``[N]`` / ``[N, dim]``, including ``sequence_ids``
  and ``grouping_field``. Tokenizer ``objective_fields=`` selects which raw step
  keys are packed (replaces ``extra_fields`` for PPO/GRPO columns such as
  ``old_log_prob`` / ``advantage``).
- ``TokenBatch.grouping_ids`` ``[L]`` (attention array) plus step-level
  ``objective_fields[grouping_field]``: same id may attend, different ids never attend.
  Absolute ids typically come from the tokenizer ``grouping_field`` (typically
  ``task_index``); FlexDecode masks by equality (no relative remapping /
  boundary advance).
- ``NumericEmbedder`` / ``TextEmbedder`` tables keyed by modality name; forward
  validates batch ``modality_map`` names/types against the embedder config.
- ``FlexDecodeSession.reset_rows``: zero selected per-sequence decode lengths so
  a cleared stream can restart without rebuilding the whole batch.

### Removed
- ``LoRAConfig.targets`` (and the default q/k/v/o/gate/up/down list).
  ``apply_lora`` wraps every ``nn.Linear``.
- ``EpisodeTaskDqnObjective`` ``episode_td_lambda`` and ``task_td_lambda``.
  The episode head is one-step TD; the task head is the full in-run
  return (skips to the next episode start).
- ``AwrObjective`` and ``examples/14_train_offline_awr.ipynb``.
- ``TextTokenizer(format=)`` (the whole-step template). Text values
  render through per-field ``format=`` only.
- ``flex_packed_forward`` and the ``mouse_core.models.backbone.flex_train``
  module (a separate FlexAttention training forward with its own decoder
  loop, whole-stack compile, and ``InductorError`` fallback).
  ``packed_forward(train_kernel="flex")`` is the FlexAttention training
  path now, sharing everything but the attention call with ``"varlen"``;
  ``FlexDecodeSession`` still handles cached decoding.
- ``examples/11_train_offline_dqn_model_delay.ipynb``. Delayed Q is
  ``model.copy()`` in every DQN example.
- ``AdamWFp32`` and ``Polyak(fp32_shadow=)``. Every trainable parameter is
  fp32 — the whole model under full fine-tuning, or the LoRA adapters plus
  encoder / heads over a frozen bf16 base — so there is nothing for fp32
  masters or shadows to protect. Direct bf16 fine-tuning of the backbone is
  gone; ``AdamW`` and ``Polyak`` reject trainable non-fp32 parameters.
- ``TextEmbedderModalitySpec`` and embedder-side text field / format
  specs. Reconstruct ``TextTokenizer`` for the data pipeline after
  ``load_model``.
- ``Selector``. Keep/rename is the tokenizer's ``input_field`` /
  ``output_field`` (and ``objective_fields``). Extra step keys are ignored.
  Train is ``compose(augmenter, tokenizer)``; eval is the tokenizer.

### Fixed
- ``examples/07`` and ``08`` pass ``grouping_field="task_index"`` on
  ``PpoObjective`` / ``GrpoObjective``. Without it, a sampled window
  that crosses a task on the same ``sequence_ids`` trains the boundary
  pair (wrong action/reward from the new task). ``task_done`` on the
  last row of the old task discounts the incoming pair only.
- ``left_align_content`` takes ``token_lengths`` so an idle decode row
  (zero new tokens) is not treated as length 1.
- ``grouping_field`` set but missing from ``objective_data`` raises
  instead of silently training across task boundaries.
- Hub / ``from_dataset`` / DataLoader rows unwrap 0-d arrays the same
  way ``Datastore.append`` does.
- ``pack_token_batch`` rejects negative ``sequence_ids`` before
  group-prefix bookkeeping, and requires every stacked objective key
  on every step.
- ``Augmenter`` raises ``KeyError`` when a configured input field is
  missing from the step.
- ``FlexDecodeSession.reset_rows`` drops the captured CUDA graph.
- PPO / GRPO reject multi-token ``head_output_count`` layouts (one
  prediction row per step).
- Action ids outside ``[0, A)`` raise in DQN / PPO / GRPO.
- Growing the decode page pool no longer holds the old K/V tensors and a
  2× copy at the same time (the deployment memory spike).
- ``scripts/install.sh`` uses ``return`` instead of ``exit`` so
  ``source scripts/install.sh`` no longer kills the calling shell on
  failure, and ``--refresh`` re-resolves git extras
  (``mouse-gym`` / ``procedural-frozenlake``) to the current head.
- Cached-decode RoPE (``_decode_rope_positions``) uses the same stable
  sort + cummax as ``packed_rope_positions`` instead of pairwise
  ``[B, S, S]`` / ``[B, S, cache]`` tables. A long prefill (8 × 16384)
  no longer allocates ~16 GiB just to count grouping ids.
- Packed train and cached decode take the backbone **base** dtype (skipping
  fp32 LoRA adapters) instead of ``next(parameters())``, so a LoRA stack
  still runs the bf16 kernels if parameter order puts an adapter first.
- Cached decode compiles ``create_block_mask`` once with a stable
  ``mask_mod`` holder, so the compiled wrapper is reused across steps.
- ``push_to_hub`` and ``push_stores_to_hub`` with ``clear=True`` delete
  the existing Hub dataset repository, upload the new files with
  ``viewer: false``, then set ``viewer: true`` so converted parquet
  rebuilds.
- ``DqnObjective`` / ``LayerwiseDqnObjective`` detach delayed Q before
  the Bellman target, so a gradient tape on the delayed tensor cannot
  flow into the TD error.
- Delayed Q is produced by the delayed model under
  ``torch.no_grad``, so it never records an autograd graph.
  ``DqnObjective`` still detaches delayed Q before the Bellman target.
- ``Qwen3Backbone(pretrained=...)`` and ``LlamaBackbone(pretrained=...)`` copy
  ``rope_parameters`` from the HuggingFace config. Without this, Qwen3-0.6B
  was built with default ``rope_theta=1e4`` instead of the checkpoint's
  ``1e6`` (RoPE frequencies are computed from config, not loaded as weights).
- ``NumericEmbedder`` Fourier modalities honor per-field ``std=`` (same as
  discrete tables). Previously every Fourier field used the embedder-wide
  ``std`` only.
- Example notebooks, model-card tokenizer snippet, and tokenizer / objective
  docs list ``episode_done`` and ``task_done`` in ``objective_fields=`` (input
  fields are not auto-copied into ``objective_data``).
- ``examples/08_train_online_grpo.ipynb`` stops a branch on ``task_done != 0``
  instead of the old 5-code ``done in (3, 4)``.
- Model-card tokenizer snippet no longer embeds a Grouper example, so card
  generation no longer raises ``ValueError`` on the f-string.
- ``PpoObjective``: GAE advantages and returns are detached. The policy
  surrogate no longer backpropagates through the value head via the
  advantage (previously the value head received a spurious policy gradient
  even with ``vf_coef=0``).
- ``Polyak``: interpolation runs in fp32 (every interpolated parameter is
  fp32). With a small ``tau`` (e.g. ``5e-4``) a direct bf16 lerp rounded
  every update away and the delayed encoder/backbone never moved.
- ``StaticFourierFeatures`` keeps its frequency/phase tables in fp32 through
  ``module.to(dtype=bfloat16)`` and evaluates ``cos(ωx + b)`` in fp32. Under
  bf16 the phase carried radians of error for ``|x| ≳ 1``, so Fourier
  (reward / continuous) embeddings were mostly noise on the recommended CUDA
  bf16 configuration. Callers cast the fp32 features to the compute dtype.
- RoPE positions use one rule everywhere — the count of earlier tokens with
  the same ``(sequence, grouping_id)`` — in the CPU/eager train path, the
  FlexAttention train path, and cached decode. Training previously reset the
  counter per contiguous run, so a grouping id that recurred after another id
  got different positions in training than in inference.
- ``TokenBatch`` validates ``sequence_ids``: in ``[0, B)`` and non-decreasing
  (each sequence one contiguous block, in order). Interleaved ids used to be
  silently mis-padded in the batched path.
- Objective columns take their dtype from every step, not the first one: a
  float value anywhere makes the column float32. Previously an int-typed
  first step (e.g. ``reward=0``) made the column int64 and truncated later
  float rewards. Mixed ranks in one column now raise ``ValueError``.
- Learnable modality tables are named by their ordinal among learnable
  specs (``__learnable_0``, ``__learnable_1``, …) in both the embedder and
  the tokenizer. Naming by raw list index broke ``load_model`` (missing /
  unexpected ``state_dict`` keys) whenever a multi-field spec preceded a
  learnable one.
- ``TextEmbedder`` save/load: ``save_model`` records ``vocab_size`` /
  ``padding_idx`` and ``load_model`` rebuilds the table from them (no Hub
  download), so models built with ``embed_tokens=`` round-trip. Exactly one
  of ``embed_tokens=`` / ``pretrained=`` / ``vocab_size=`` must be given.
- ``Qwen3Backbone(pretrained=...)`` only accepts ``model_type == "qwen3"``
  configs (Qwen2 / MoE checkpoints built a partially-matching model whose
  own weights were dropped). Pretrained loading also warns about checkpoint
  tensors with no matching backbone tensor (beyond layers dropped by
  ``num_layers=``), not just backbone tensors left random-init.
- ``TextTokenizer`` and ``NumericTokenizer`` share one ``objective_fields``
  copy rule: a missing input raises ``KeyError`` (the text tokenizer used to
  fill ``0`` silently), length-1 vectors stay vectors, and non-numeric values
  raise ``TypeError``.
- ``continuous`` modalities raise ``ValueError`` when a step value's length
  differs from ``dim=`` (short vectors were zero-padded, long ones truncated).
- ``skip=`` on a vector (``continuous``) modality compares elementwise
  (``True`` when every element matches a scalar ``skip`` or a same-shape
  vector) instead of raising on ambiguous array truth.
- ``DataLoader``: worker exceptions are delivered out-of-band and surface on
  the next ``next_batch()`` with the original exception as ``__cause__``,
  even when the prefetch queue is full (previously the error could be dropped
  and only ``"All prefetch workers stopped unexpectedly"`` remained).
  ``batch_size < 1`` and ``prefetch < 1`` raise ``ValueError`` (``prefetch=0``
  used to mean an unbounded queue).
- ``Datastore.__getitem__`` accepts an int / slice / index array, supports
  negative indices, raises ``IndexError`` when out of range (instead of
  ``TypeError`` / ``AttributeError``), and returns copied rows so callers
  cannot mutate the store through the result.
- Hub / ``Datastore`` docstring examples call the keyword-only functions with
  keywords (the positional forms raised ``TypeError``); the stale
  ``encode_hf_rows`` reference is gone.

### Removed
- Implicit "last token of each step is the head-output token" rule. Head-output
  positions now come only from the tokenizer input field flagged
  ``head_output: True``; tokenizers without exactly one flagged field raise.
- ``TextTokenizer.MODALITY_TEXT`` / ``MODALITY_VISION`` integer constants.
  They were wrong whenever only an image modality was declared (vision was
  local index 0); resolve indices via ``StepTokens.modality_names``.
- ``StaticFourierFeatures(dtype=...)``: the tables are always fp32.
- ``Grouper``. Tokenizer ``grouping_field=`` names the step key used for
  attention isolation (typically ``task_index``). Keep that key on the
  step so the tokenizer can read it. For no isolation, stamp a constant
  column on the step.
- Combined 5-code ``done`` step field and objective ``done_key`` (use
  ``episode_done`` / ``task_done`` and ``episode_done_key`` / ``task_done_key``).
- Vector-DQN, entirely: ``VecDqnObjective``, ``VectorActionValueHead``,
  ``vector_action_scores``, ``rope_rotate``, the ``"action_vector"`` head name
  (with ``HeadSpec.vec_dim`` / ``bias_scale`` and
  ``polyak_update(action_vector_tau=)``), example notebook
  ``05_train_offline_vec_dqn.ipynb``, and its tests.
- ``concat_token_batches`` (replaced by ``pack_token_batch`` over ``StepTokens``).
- Shared ``ModalitySpec`` / ``TextModalitySpec``. Embedder modalities use
  ``field=`` (modality name). Tokenizers use ``input_field`` / ``output_field``.
- ``Filter`` / ``Filter(keep_fields=...)`` (the tokenizer reads only
  ``input_fields`` / ``objective_fields`` / ``grouping_field``).
- ``Augmenter`` without ``seed_field`` (and the per-call streaming ``generator``
  path); draws are always keyed by ``seed_field`` so steps that share an id
  share permute/scale/shift.
- ``Augmenter(keep_fields=...)`` (the tokenizer reads only the fields it
  needs).
- ``Encoder.prepare`` / ``make_preparer`` and ``DataLoader(preparer=)`` (replaced by
  data-pipeline tokenizers and ``DataLoader(transform=)``).
- ``DataLoader`` stage kwargs ``augmenter=`` / ``filter=`` / ``grouper=`` /
  ``tokenizer=`` (compose outside; pass ``transform=``).
- Batch-level stage APIs (``list[list[dict]]`` entrypoints) — stages are per-step only.
- ``Grouper`` ``type`` / ``boundary`` / ``boundary_values`` / ``is_boundary_value``
  and decode ``TokenBatch.grouper`` / ``row_grouping_id`` / boundary advance
  (copy ``fields`` input→output only).
- ``build_numeric_embedder`` / ``build_text_embedder`` and ``Encoder.make_tokenizer`` (tokenizer and embedder are constructed separately).
- ``TokenBatch.token_types`` / ``token_ids`` / ``scalars`` (renamed; no aliases).
- Hard-coded ``done in (3, 4)`` / ``isolate_tasks`` mask-id logic.
- ``AttentionGrouping`` / ``attention_grouping=`` (renamed to ``Grouper``).
- ``TokenBatch.task_ids`` / ``col_values["task_id"]`` and later ``mask_ids`` /
  ``mask_id`` (renamed to ``grouping_ids`` / ``grouping_id``; assigned by calling
  ``Grouper``).
- ``TokenBatch.step_ids`` (unused; step↔token mapping uses ``prediction_indices``).
- Example ``model.backbone.model.compile()`` calls. CUDA train/decode never invoke
  the HuggingFace ``model.forward`` (they use FlexAttention packed train /
  ``FlexDecodeSession``); compiling the HF module was a no-op. FlexAttention
  still compiles itself under bf16/fp16.
- ``Model.forward`` / embedder ``forward`` raw ``list[list[dict]]`` fallback — both
  accept ``TokenBatch`` only. Online / eval: ``pack_token_batch([transform(s) for s in ...])``.
- Optional ``DataLoader`` tokenizer / raw ``next_batch()`` return — ``transform=`` is
  required and ``next_batch()`` always returns a ``TokenBatch``.
- ``batch_field`` helper and tokenizer/embedder ``extra_fields`` (replaced by
  tokenizer ``objective_fields=`` keep-list).
- Per-token ``TokenBatch.kinds`` / ``KIND_DISCRETE`` / ``KIND_CONTINUOUS`` on the
  batch (kind comes from ``modality_map`` by name).
- ``DataLoader`` ``pack`` / ``pad`` flags and train-time ``segment_ids`` plumbing.
- ``TokenBatch.col_values`` (renamed to ``objective_fields``).
  Packing/padding short windows and pack-seam isolation are gone (one public path).
- ``TokenBatch.lengths``: per-sequence step counts are derived from
  ``objective_fields["sequence_ids"]`` + ``B`` via ``TokenBatch.step_counts()``
  (``step_counts_from_sequence_id``).
- Dead packing helpers (``pack_and_pad_rows``, ``pack_live_step_tokens``,
  ``counts_from_prediction_indices``, …); only ``left_align_content`` remains.
- Compat aliases / unused modules: ``DiscreteEmbedder``, ``RandomFourierFeatures``,
  ``NormalizedPixel``, ``PosLinear`` / ``ScaledPosLinear``, ``build_heads``,
  TextEmbedder vision-tower path, ``DataLoader.set_preparer``, and
  ``_segment_*`` attention helpers.
- Removed NumericEmbedder kwargs (``modality_fusion``, ``include_type_token``, …)
  and unused ``ModalitySpec`` fields (``size``, ``in_min``, ``in_max``).

### Changed
- Tokenizer and embedder are constructed independently (no paired ``build_*`` / ``make_tokenizer``). Examples define ``transform`` + ``DataLoader`` before the ``Model``.
- ``TokenBatch`` lives in ``mouse_core.data`` (with augmenter / tokenizer /
  grouper). Embedders are parameter-only ``nn.Module``s over that batch.
- Public constructors and helpers are **keyword-only** (``def f(*, ...)`` / ``def m(self, *, ...)``):
  ``Model``, encoders, backbones, objectives, ``DataLoader``, hub push/load helpers,
  ``Model.head``, ``FlexDecodeSession.forward``, and related utilities. Call sites must
  use keyword arguments (``Model(encoder=..., backbone=..., heads=...)``).
  ``nn.Module.forward`` methods that are invoked via ``module(...)`` (e.g. ``Model.forward``,
  head ``forward``) keep a leading positional tensor/batch argument so PyTorch's
  ``__call__`` still works.
- Training batches are **ragged**: ``sequence_length`` is a max window length;
  each of ``B`` sequences is one contiguous store slice of length ``1 .. S_max``.
  ``DataLoader(transform=...).next_batch()`` always returns a ``TokenBatch``.
- ``step_token_indices`` renamed to ``prediction_indices`` (and
  ``counts_from_step_token_indices`` → ``counts_from_prediction_indices``).
- ``TokenBatch``: variable per-sequence step counts; flat
  ``prediction_indices`` ``[N]``, ``objective_fields`` ``[N]`` (+ ``sequence_ids``).
  No stored ``lengths`` / ``segment_ids`` fields.
- ``Model.forward`` training path: predictions and ``objective_data`` are flat
  ``TokenBatch[N]`` (``N = len(prediction_indices)``). Flex / CPU document
  attention masks by ``(sequence_ids, grouping_ids)`` (causal within the same
  grouping-id run). Cached decode applies the same isolation (per-slot grouping-id
  buffer + mask; RoPE resets per grouping-id run). Cached decode stays rectangular
  ``[B, S]``.
- Objectives (DQN / Layerwise / PPO / GRPO): flat ``x[:-1]`` / ``x[1:]`` with
  pair weight ``1`` when ``sequence_ids[i] == sequence_ids[i+1]`` and, when
  ``grouping_field=`` is set, ``objective_data[grouping_field]`` matches across
  the pair; otherwise weight ``0``. All-zero weights yield loss ``0``.
- Example notebooks build ``train_transform = compose(augmenter,
  tokenizer)`` and ``eval_transform = tokenizer``
  (online typically uses one tokenizer), pass
  ``DataLoader(transform=train_transform)``, and decode via
  ``pack_token_batch([eval_transform(s) for s in ...])``.
  Tokenizer ``grouping_field="task_index"``; tokenizer specs use
  ``input_field`` / ``output_field``; embedder modalities use ``field=``.
- Example notebook constants renamed: ``MAX_EPISODE_STEPS`` →
  ``MAX_STEPS_PER_EPISODE``, ``EPISODES_PER_TASK`` → ``MAX_EPISODES_PER_TASK``
  (env kwargs ``max_episode_steps`` / ``episodes_per_task`` unchanged).
- Example ``run_eval`` is a lockstep **env-step** budget: ``EVAL_STEPS`` /
  ``num_steps`` (not tasks). Contexts persist across cycles so a window may
  finish zero or many tasks; scores come from ``env.metrics`` (cleared at the
  start of each call). Attention is task-isolated by mask, so task boundaries
  do not clear context or reset/rebuild KV. The KV cache is rebuilt once at the
  start of each call from persisted contexts (trimmed to ``max_cache``), then
  only when the grow/``max_cache`` policy requires. Training notebooks share
  one identical ``run_eval``; inference adds frame capture on the same contract.

### Fixed
- ``Augmenter`` mask decisions are drawn per step (one Bernoulli draw per
  modality per call) instead of once per ``seed_field`` key per generation,
  which masked a modality for every step of a task across a whole batch.
- ``Augmenter.reseed()`` discards the draw cache; previously it kept entries
  for every past ``(generation, key)`` pair and grew without bound over
  training.
- Tokenizers raise ``KeyError`` when an ``objective_fields`` key is missing from a
  step instead of silently filling ``0.0`` (which trained objectives on zero
  ``old_log_prob`` / ``advantage`` columns). Notebooks ``07`` / ``08`` stamp
  the objective-only columns explicitly on eval and in-flight rollout rows.
- Online rollouts (``03``, ``07``) bound the KV cache with the same
  grow-then-rebuild ``kv_policy`` as ``run_eval`` (``max_cache`` /
  ``start_cache``); previously ``run_rollout`` grew one cache across the whole
  call. Rollout contexts are plain lists trimmed to ``max_cache`` per call
  (the ``deque(maxlen=...)`` contexts are gone).
- ``Augmenter`` draws are seeded with a stable digest instead of Python's
  per-process salted ``hash()``, so ``Augmenter(seed=...)`` (and mask draws)
  reproduce across interpreter runs.
- Offline example notebooks (``02``, ``04``, ``06``) no longer augment at eval:
  ``pack_rows`` uses ``eval_transform`` (tokenizer, no augmenter).
  Previously the model chose actions in the augmenter's permuted label space
  while the env executed them as raw ids, so the executed action was not the
  one the model selected.
- ``08_train_online_grpo.ipynb`` forks on a persistent per-trunk step counter.
  The old ``len(context) % BRANCH_EVERY`` trigger saturated once the context
  deque reached ``MAX_CONTEXT`` (a multiple of ``BRANCH_EVERY``) and then
  forked a full GRPO group on every trunk step.
- ``09_inference.ipynb`` runs again: added the missing ``numpy`` and
  ``mouse_core.models.kv_policy`` imports and fixed the ``eval_env`` /
  ``env`` naming mismatch.
- Example ``run_eval`` now appends each step to ``contexts`` immediately after
  ``env.step``, so the last transition of a call is not dropped across eval
  cycles (previously append ran only at the start of the next iteration).
- Flex train / flat RoPE positions use a sync-free ``cummax`` run reset (no
  ``.item()`` for run count). Embedder type scatters skip host ``.any()`` checks.

### Changed
- CUDA training/inference examples use ``preferred_dtype(device)`` (``bfloat16`` on
  GPU, ``float32`` on CPU) via ``Model.to(device=..., dtype=...)``. Encoder and
  backbone run in bf16 so FlexAttention compiles; heads stay float32. Training
  in float32 on CUDA falls back to the unfused Flex path and warns once.
- ``flex_packed_forward`` caches the compiled FlexAttention kernel per device/dtype
  instead of recreating ``torch.compile(flex_attention)`` every step.
- Example notebooks: inference moved to ``09_inference.ipynb`` (was ``04``);
  layerwise / text / PPO / GRPO training notebooks renumbered to ``04`` /
  ``06``–``08`` (``05`` was the vec-DQN notebook, since removed).
  All training notebooks run greedy held-out eval on a separate ``GroupEnv``
  (seed stream offset by ``EVAL_SEED_OFFSET``), with eval helpers defined locally
  in each notebook.
- All example notebooks build environments in a dedicated **Build Environment**
  section immediately after imports (train and held-out eval envs together when
  both are used).
- Example notebook import / constant cells use one compact formatting style
  (grouped imports, aligned trailing comments, no sparse blank lines).
- Training example notebooks use a uniform cycle loop: ``NUM_CYCLES`` drives the
  outer loop; ``run_train`` / ``run_eval`` / ``run_rollout`` each take
  ``num_steps`` from ``TRAIN_STEPS`` / ``EVAL_STEPS`` / ``ROLLOUT_STEPS``.
  Eval runs once per cycle (``EVAL_EVERY*`` schedules removed).
  Each of ``run_eval`` / ``run_rollout`` is defined in its own notebook cell;
  ``run_train`` shares a cell with optimizer / objective setup. Those helpers
  are grouped together after model / buffer setup and immediately before the
  outer ``## Run`` cycle loop.
  ``run_eval`` / ``run_rollout`` leave the model in ``eval``; ``run_train``
  calls ``model.train()``.
- Offline training notebooks use the shared ``EPISODES_PER_TASK`` /
  ``MAX_EPISODE_STEPS`` constants (removed ``EVAL_EPISODES_PER_TASK`` /
  ``EVAL_MAX_EPISODE_STEPS``).
- Example ``run_eval`` / ``run_rollout`` keep row **contexts** across cycle
  calls and rebuild the **KV cache** from those contexts each call (cache does
  not persist between calls).
- ``examples/01_collect_dataset.ipynb`` ramps ``oracle_prob`` linearly from
  ``ORACLE_PROB_START`` (default ``0.0``) to ``ORACLE_PROB_END`` (default ``1.0``).
- ``NumericEmbedder`` modality type ``rff`` renamed to ``fourier`` (static
  Fourier features; not random). No ``rff`` alias.

### Added
- ``preferred_dtype(device)``: returns ``torch.bfloat16`` on CUDA and
  ``torch.float32`` otherwise (exported from ``mouse_core.models``).
- ``TokenBatch``: flat concatenated token stream (no padding) with parallel
  ``token_types`` / ``token_ids`` / ``scalars`` / ``sequence_ids`` / ``step_ids`` /
  ``prediction_indices`` (step counts via ``sequence_ids`` + ``B``). Built by
  ``Encoder.prepare`` / ``make_preparer()`` and consumed by embedders and
  ``Model.forward``.
- ``StaticFourierFeatures``: deterministic log-spaced Fourier features (buffers
  only; no ``nn.Parameter``). One token per real scalar.
- ``DataLoader(..., preparer=encoder.make_preparer())``: workers run
  sample → augment → prepare and return a ``TokenBatch``.
- ``flex_packed_forward``: FlexAttention training over a packed flat sequence
  masked by ``sequence_ids`` (CUDA). CPU uses an equivalent SDPA document mask
  (Flex has no backward on CPU).
- ``mouse_core.models.kv_policy``: grow-then-rebuild helpers
  (``resolve_cache_bounds``, ``rebuild_starts``, ``cache_needs_rebuild``) for
  cached inference. Examples ``03``, ``07``, and ``15`` use ``max_cache`` +
  ``start_cache`` instead of a sliding ``deque(maxlen=...)`` paired with a
  never-rebased KV session.

### Removed
- ``modality_fusion`` / ``include_type_token`` / ``type_embedding_std`` /
  ``token_data_len`` / continuous ``method="linear"`` / learnable RFF weights /
  numeric raw-pixel ``ImageEmbedder``. Tokens are always concatenated; reals use
  static Fourier; images require an image tokenizer (``image_tokenizer=``).
- `action_modality` / `observation_modalities` helpers and `NumericEmbedder.infer_max_num_actions`.
  Modalities are declared with generic ``ModalitySpec`` field names and types
  (``discrete`` / ``fourier`` / ``continuous`` / ``image`` / …); env-specific field naming belongs
  at the call site.
- Padded ``embeds [B, L, D]`` training path and SDPA segment float masks for
  training (replaced by flat concat + Flex / document mask).

### Changed
- ``NumericEmbedder`` / ``TextEmbedder``: CPU ``prepare`` builds ``TokenBatch``;
  ``forward`` only does typed GPU embedding gathers / static Fourier →
  ``embeds [L, D]``. ``Model.forward`` accepts ``TokenBatch`` or raw steps
  (online); pools via ``prediction_indices`` to flat ``[N, D]`` (train) or
  rectangular ``[B, S, D]`` (cached decode).
- `DataLoader` background workers are now **threads** on free-threaded CPython
  (`3.14t`) so `num_workers > 1` uses multiple CPU cores while sharing the HF
  Dataset snapshot and prepared ``TokenBatch`` objects in-process (no
  multiprocessing queue pickle). ``num_workers > 0`` requires a free-threaded
  build with the GIL disabled. Install/CI temporarily set ``PYTHON_GIL=0``
  because current ``transformers`` pins ``tokenizers<=0.23.0``, which re-enables
  the GIL on import; drop that once ``transformers`` allows ``tokenizers>=0.23.1``
  (see ``CONTRIBUTING.md``). ``refresh()`` restarts worker threads against a
  fresh store snapshot. Minimum Python raised to **3.14**.
- Development setup (`scripts/install.sh`), CI, publish workflow, and Pyright
  now target free-threaded Python 3.14t; Python 3.13 is no longer supported.

### Added
- `GrpoObjective`: clipped policy loss with **group-relative** advantages (no critic). Caller stamps `advantage` via `group_relative_advantages` over G branch returns; inject with `batch_field` alongside `old_log_prob`.
- `examples/09_train_online_grpo.ipynb`: branched online GRPO — trunk growth, `deepcopy` env forks at many context lengths `L`, stochastic completions, group z-score advantages.
- `PpoObjective`: clipped PPO with GAE over the same done-code discounts and pack-segment masking as the DQN family. Reads `predictions["action"]` (logits) and `predictions["value"]` (scalar V); optional `objective_data["old_log_prob"]` for multi-epoch updates (inject via `batch_field`). Helpers: `sample_discrete_action`, `batch_field`.
- `examples/08_train_online_ppo.ipynb`: online on-policy PPO (`DiscreteActionHead` + scalar `value` head, stochastic rollouts with stored behavior log-probs).
- `TextEmbedder`: step fields → pretrained embeddings via a whole-step ``format`` template plus modality kinds ``text`` (value → string via per-field ``format`` → tokenizer), ``token`` (integer id → single ``embed_tokens`` row), or ``image`` (vision span). No learnable scratch tokens (those remain ``NumericEmbedder``-only); heads read the last token of each step. ``col_values`` dtypes are inferred from the batch data. Optional `skip` omits that field's fragment/span (literals such as commas stay). Emits flat `[B, L, D]` embeds plus `prediction_indices`. See `examples/07_train_offline_text.ipynb`.
- `examples/07_train_offline_text.ipynb`: offline DQN with `TextEmbedder` (`token` action + `text` fields); documents `type: "image"` for vision-language checkpoints.

### Changed
- `StepEmbedder` renamed to `NumericEmbedder` (no alias). Modality field `absent` renamed to `skip`: matching values omit that modality from the step's fusion instead of embedding a sentinel. Both `NumericEmbedder` and `TextEmbedder` pack variable-length per-step spans into flat `embeds [B, L, D]` with `prediction_indices [B, S]` (no fixed tokens-per-step / `[B, S, T, D]` axis). `Model` / Flex decode derive token counts and pad masks from indices only. `TextEmbedder` does not truncate per step (no `max_tokens_per_step`); sequence-length limits belong at the sequence / context level if needed.
- `DataLoader` accepts ``pad=True`` as an alternative to ``pack=True`` (mutually exclusive). Short store suffixes are right-padded by repeating the last real row; each pad step gets a unique ``segment_id`` so attention/RoPE and TD objectives isolate pads the same way as pack seams. Short stores are allowed at construction when either ``pack`` or ``pad`` is set.
- `DataLoader.next_batch()` now returns `(batch, segment_ids)` instead of injecting an `is_seam` flag into row dicts. With `pack=True`, `segment_ids` label which independently sampled pack slice each step came from (`0`, `1`, … within a sequence); with `pad=True`, the real suffix shares id `0` and each pad step gets its own id; with neither, every id is `0`. `Model.forward(..., segment_ids=...)` builds a same-segment causal attention mask, resets RoPE `position_ids` at each new segment, and places `segment_id` in `objective_data`. TD objectives (`DqnObjective`, `LayerwiseDqnObjective`, `VecDqnObjective`) exclude pairs whose adjacent steps have different `segment_id` values. Example notebooks updated (no `"is_seam"` in `keep_fields`).

### Added
- Experiment scripts under `scripts/experiments/`: `train_offline_dqn.py` mirrors `examples/02_train_offline.ipynb`; `compare_offline_datasets.py` trains on both an oracle-ramp Hub dataset and an always-random Hub dataset and writes a side-by-side `comparison.md` (default ids `mouse-example-dataset` / `mouse-example-dataset-random`).

### Changed
- `examples/05` and `examples/06` are offline notebooks modeled on `02_train_offline.ipynb` (Hub load → `DataLoader` + `Augmenter` → train → `push_model_to_hub`), not online rollouts. Renamed to `05_train_offline_layerwise_dqn.ipynb` (`LayerwiseDiscreteActionValueHead` / `LayerwiseDqnObjective`) and `06_train_offline_vec_dqn.ipynb` (`VectorActionValueHead` / `VecDqnObjective`).
- `examples/01_collect_dataset.ipynb` uses `NUM_ENVS = 30` and `STEPS_PER_ENV = 50_000` (was 50 × 30,000), matching online notebook `03` while keeping the **1.5M** transition budget.
- `examples/01_collect_dataset.ipynb` adds `ORACLE_PROB_END` (default `1.0`): `oracle_prob` ramps linearly from `0` to that value. Set `0.0` for an always-random dataset to compare offline DQN against online exploration without oracle demos; use a distinct `DATASET_ID` (e.g. `mouse-example-dataset-random`) so the expert dataset is not overwritten.
- Fixed a **GPU memory leak** in `FlexDecodeSession`: `mask_mod` closed over `self`, creating a reference cycle that kept KV buffers alive until cyclic GC ran. Between online rollout and train that often never happened, so each rollout's cache could remain allocated and OOM after a few cycles. `mask_mod` now closes over a dict holder instead. Online notebook `03` uses `NUM_ENVS = 30` and `STEPS_PER_ROLLOUT = 500` (50 OOMs on ~24 GiB fp32) so runs still match offline at **1.5M** transitions / **20k** grads; it drops the Flex session + `torch.cuda.empty_cache()` between phases.
- Aligned with `mouse-gym`: step field `time` is now `step_index` (0-based within the episode; 0 on reset frames), and `episode_index` counts episodes within the current task (resets to 0 at task start). Example notebooks document the new fields; `StepEmbedder` / `Augmenter` default absent/mask value `-1` applies to `step_index` instead of `time`.
- `examples/04_inference.ipynb` replay capture builds **one continuous MP4 per env** (`NUM_ENVS` movies): all frames are concatenated across episodes and tasks so fog-of-war reveals accumulate within a task as the env renders them.
- Example notebooks use `EPISODES_PER_TASK = 20` (20-episode task budget per map).
- `DqnObjective` and `LayerwiseDqnObjective` metrics `q_values_mean`, `q_values_std`, `q_values_min`, and `q_values_max` now report **max online-network Q at the current state** (`max_a Q(s_t, a)`) instead of target-network or taken-action values; `LayerwiseDqnObjective`'s per-layer `layer_{i}_q_mean` uses the same current-state max at each layer. `VecDqnObjective` score metrics now report the parallel quantity for vector heads (`max_a |score(s_t, a)| / π` on valid transitions). The separate `q_values_target` metric was removed from `DqnObjective` as redundant.
- Cached decoding (`Model.forward(..., use_cache=True)`) now runs through **`FlexDecodeSession`** (`mouse_core.models.backbone.flex_decode`): FlexAttention block-sparse attention with a per-sequence KV buffer and per-row RoPE positions, instead of HuggingFace `past_key_values` with left-padded dense attention masks. Training and uncached forwards still use the backbone SDPA path unchanged. On every cached call each row may contribute any number of new steps (including zero) with no lockstep assumption; each row decodes exactly as it would alone (verified in `tests/test_kv_cache.py`). On CUDA the flex kernel compiles automatically inside the session; `model.backbone.model.compile()` now speeds up **training** forwards only, not cached rollout/inference decode.
- `Model.forward` ragged-batch decoding (variable row lengths when `use_cache=True`) is unchanged at the API level: shorter rows are still left-padded for the encoder only; pad tokens never enter the KV cache and are masked out of attention by the flex session.
- `examples/04_inference.ipynb` evaluates with **batched incremental inference**: all envs' new steps are stacked into one `[NUM_ENVS][1]` batch sharing a single batched KV cache, replacing one `B=1` model call per env per timestep (~8× faster model time for 10 envs; greedy actions and Q-values are unchanged).
- Online training notebook `03` collects rollouts with **batched lockstep inference over one `GroupEnv`**: all `NUM_ENVS` (50) envs step together, sharing a single batched KV cache (ragged per-env context prefill, epsilon-greedy catch-up chunks), replacing both the one-env-at-a-time round-robin visits and the intermediate group/cursor rotation machinery (`ENVS_PER_GROUP`, `GROUPS_PER_ROLLOUT`, `STEPS_PER_ENV`, `env_cursor`, and `ENV_STEPS_PER_CYCLE` are gone). Each rollout runs `STEPS_PER_ROLLOUT` (300) lockstep steps followed by `GRADIENT_STEPS_PER_ROLLOUT` (200) optimizer updates; over 100 rollouts the run gathers **1.5M transitions — the same data budget as the offline dataset** from `01_collect_dataset`, making offline and online training directly comparable on both gradient and data budgets. `LEARNING_STARTS` is 15,000 (one rollout) and `EXPLORATION_ENDS` is 1,500,000, so the linear ε decay spans the full run — mirroring the offline dataset's oracle ramp, which anneals random→expert over its whole collection run.
- Example notebooks that run a model (`02`–`06`) compile the transformer backbone in place with `model.backbone.model.compile()` right after model construction/loading. This speeds up **uncached training** forwards after a one-time warmup; cached rollout/inference decode uses the built-in FlexAttention session instead. The encoder and heads stay eager.
- Minimum Python version raised from 3.12 to **3.13** (`requires-python = ">=3.13"`). Development setup (`scripts/install.sh`), CI, publish workflow, and Pyright config now target 3.13; Python 3.12 is no longer supported.
- Environment backend switched from `mouse-env` to [`mouse-gym`](https://github.com/micahr234/mouse-gym) plus [`procedural-frozenlake`](https://github.com/micahr234/procedural-frozenlake). All example notebooks import `EnvConfig` / `make_env` / `make_group_env` from `mouse_gym` and register `Procedural-FrozenLake-v1` via `import procedural_frozenlake`.
- `mouse-gym` step outputs are NumPy-based and expose the Gymnasium `info` dict verbatim: expert Q-values are read from `output["info"]["q_star"]` (enabled with the `emit_q_star=True` env kwarg) instead of the flattened `info_q_star` key; `01_collect_dataset` flattens them back into an `info_q_star` dataset column for `SpObjective` / `SvObjective`. `env.tracker` is now `env.metrics`.
- Expert Q\* from Procedural Frozen Lake is no longer degenerate: value iteration discounts with `q_star_gamma` (default `0.999`), so `argmax(q_star)` breaks ties toward shorter paths instead of collapsing to a fixed action. Live rewards stay unshaped — episode truncation at `max_episode_steps` is what pressures policies to make progress. Movement is controlled by `slippery_success_rate` (default `1/3`); set it to `1.0` for deterministic dynamics in the examples.
- `Datastore.append` now unwraps 0-dim arrays/tensors to plain Python scalars at append time, so NumPy scalar step fields survive the Hugging Face `Dataset` round-trip as scalars instead of 1-element lists.
- Example notebooks restructure the problem around **finite tasks**: every env runs `episodes_per_task=20` with `task_reset_options={"regenerate_map": True}`, so each task is a fresh procedural map (with a fresh id relabeling) and a budget of 20 episodes to figure it out in context. `MAX_EPISODE_STEPS` drops to `30` (was hardcoded `50`, briefly `100`), making the truncation deadline the only within-episode progress pressure.
- Training discounts now mirror the task structure instead of encoding costs: `gamma_step = gamma_episode_terminal = gamma_episode_truncated = 1.0` (undiscounted within a task — Q means "expected remaining points in this task", and hole vs. timeout deaths cost identically: one episode of the budget) and `gamma_task_* = 0.0` (hard value cut at task boundaries, matching the KV-cache reset at inference). This replaces the previous `gamma_step=0.995` + derived boundary-toll scheme in `02`, `03`, and `05`; `05`'s layerwise objective uses the same gammas at every layer (gamma `1.0` has an infinite effective horizon, so there is no finite horizon ladder to interpolate — the layerwise head is pure deep supervision).
- Dataset collection (`01`) and online training (`03`) run a plain step budget with no alignment to episode or task boundaries — the last task of each env is simply cut mid-way, and the TD objectives read boundaries from done codes wherever they land. Since map diversity now comes from per-task regeneration rather than env count, `NUM_ENVS` drops from `1000` to `50` everywhere, and offline and online use identical budgets — 50 envs × 30,000 steps per env = 1.5M transitions and 20,000 optimizer updates — so the two pipelines compare apples to apples (collection exposes this as `STEPS_PER_ENV = 30,000`, replacing `TOTAL_STEPS`).
- `examples/04_inference.ipynb` evaluates a **task budget**: each env runs `TASKS_PER_ENV` (4) held-out tasks and reports points per task (0–20) plus the mean from `env.metrics.task_cum_rewards`. The eval loop keeps per-env current-task row lists and rebuilds the shared batched KV cache with one ragged prefill whenever any env crosses a task boundary (done code 3/4), so context never leaks across maps. Every env uses `render_mode="rgb_array"` and gets one continuous full-length replay MP4 with frames concatenated across the whole eval run.
- Example notebooks that interact with live envs (`01`, `03`, `04`) report **task-level progress** from `mouse-gym`'s `env.metrics.task_cum_rewards` / `task_lengths` (recorded automatically when done codes 3/4 fire) instead of hand-rolling task totals or averaging per-episode rewards.
- Example notebooks enable `permute_obs` / `permute_actions` on every Procedural Frozen Lake env (training, collection, and held-out evaluation): each map carries its own fixed random relabeling of observation and action ids, sampled with the map from `map_seed`. No id has consistent meaning across maps, so models cannot memorize id-level layouts and must infer each map's labeling from context. `info["q_star"]` is reported in external (permuted) action order, so oracle collection is unaffected.

### Fixed
- BFloat16 GPU inference no longer raises `mat1 and mat2 must have the same dtype` after cached decode: pooled hidden states are cast to float32 at the head boundary, and `Model.to(..., dtype=...)` keeps output heads in float32 while encoder/backbone may use bfloat16 or float16 on GPU.
- `FlexDecodeSession` no longer compiles FlexAttention on CUDA float32 (Inductor has no kernel for that path, which broke `examples/04_inference.ipynb` ragged prefills). CUDA cached decode now compiles only for bfloat16/float16 and falls back to the eager flex path if compilation still fails; `04_inference.ipynb` loads the model in bfloat16 on GPU automatically.
- The `examples` extra now includes `matplotlib`, which `04_inference.ipynb` imports for replay animations; a fresh `scripts/install.sh` setup previously failed on that notebook with `ModuleNotFoundError`.
- Example notebooks that construct envs (`01`, `03`, `04`) now use the updated Procedural Frozen Lake constructor: `width`/`height` instead of removed `min_width`/`max_width`/`min_height`/`max_height`, and `slippery_success_rate=1.0` for deterministic movement (the env default is stochastic ice).
- `SpObjective` backward-direction losses (`kl-bwd`, `ce-soft-bwd`) no longer blow up to infinity when the Q targets contain `-inf` padding sentinels. Student logits are now masked to `-inf` at padded actions before `log_softmax`, so the student distribution renormalizes over valid actions in all soft loss types (`js`, `kl-*`, `ce-soft-*`). Label smoothing on soft losses now spreads mass over each row's valid actions only, keeping padded actions at exactly zero teacher probability.
- `VecDqnObjective` no longer mutates `predictions["action_vector_target"]` in place when substituting boundary target vectors; callers that read the target predictions after the objective (or invoke it twice) now see the original values.
- `Augmenter` now raises `ValueError` when direct `scale_*` / `shift_*` parameters are set on a `discrete` modality instead of silently ignoring them (they only apply to `image`).
- Online training notebook `03` previously restarted every rollout at env `0`, so with the default budgets only the first 10 of `NUM_ENVS` environments were ever visited. Rollouts now cycle through envs round-robin via a persistent `env_cursor`, so all configured environments contribute training data.

### Added
- Loading pretrained backbone weights (`Qwen3Backbone(pretrained=...)`, `LlamaBackbone(pretrained=...)`) now warns with the names of any backbone tensors that did not receive checkpoint weights (missing or shape-mismatched), instead of silently leaving them randomly initialized.
- `examples/06_train_offline_vec_dqn.ipynb`: offline Vector-DQN training (`VectorActionValueHead`, `vec_dim=2`, `VecDqnObjective`), same Hub → DataLoader → train flow as `02`.
- `LayerwiseDiscreteActionValueHead` and `action_value_layerwise` model head: one DQN value head per backbone layer, reading pooled hidden states from every transformer block.
- `LayerwiseDqnObjective`: layer `0` uses each `gamma_*_start`; the deepest layer uses the matching deep gamma. Intermediate layers get **linearly increasing effective horizon** `H = 1/(1-γ)` from shallow to deep endpoints (`gamma_l = 1 - 1/H_l`).
- `examples/05_train_offline_layerwise_dqn.ipynb`: offline layerwise DQN training (`LayerwiseDiscreteActionValueHead`, `LayerwiseDqnObjective`), same Hub → DataLoader → train flow as `02`.
- Backbones accept `output_hidden_states=True` and return per-layer hidden states (transformer block outputs) as a third return value.
- `DataLoader.refresh()` re-snapshots underlying stores and drains any prefetched batches, so online replay can pick up newly appended rows without rebuilding the loader.
- `DataLoader` accepts an optional `seed` argument (default `None`) that controls its internal NumPy RNG; when set, each worker's sampling RNG and forked augmenter receive independent child seeds derived via `numpy.random.SeedSequence(seed).spawn(...)`, so multi-worker sampling is deterministic and no two streams (across workers, or between sampling and augmentation) coincide.
- `StepEmbedder` accepts a new `type_embedding_std` parameter to control the initialisation std of the type embedding table independently from the content embedding `std`. **Required when `include_type_token=True`**; raises `ValueError` if omitted to prevent accidental type-to-content signal imbalance.

### Removed
- The `experiments/` folder (online experiment runner, summarizer, stage scripts, and result JSONs). The example notebooks are the single supported path for training and evaluation.
- The `cache_position` parameter on `Model.forward`, `Model.backbone_forward`, and every backbone `forward`. Positions for incremental KV-cache decoding are inferred automatically from the cached sequence length (verified to match full-sequence forwards bit-for-bit in tests).
- `ModernBertBackbone` (bidirectional ModernBERT adapter) and bidirectional teacher masking experiments.

### Changed
- `SpObjective` and `SvObjective` accept `targets_key` (default `"info_q_star"`) to select the per-action Q target column in `objective_data`, parallel to `DqnObjective`'s `action_key` / `reward_key` / `done_key`.

### Fixed
- `examples/03_train_online.ipynb` collect/train loop no longer consumes all env steps in a single rollout; `ENV_STEPS_PER_CYCLE` caps each cycle so DQN updates run repeatedly, and epsilon is recomputed per env transition instead of once per cycle.

### Changed
- `LayerwiseDqnObjective` metrics now include per-layer TD loss (`layer_{i}_loss`) alongside `layer_{i}_q_mean`.
- `LayerwiseDqnObjective` discount schedule is horizon-linear (even spacing in `1/(1-γ)`), replacing the earlier buildup curve.
- Example notebooks share `GRADIENT_STEPS` as the total optimizer-step budget (`TRAIN_STEPS` renamed in `02_train_offline.ipynb`). Online adds `ENV_STEPS_PER_CYCLE`, `STEPS_PER_ENV`, and `GRADIENT_STEPS_PER_CYCLE` to interleave live env interaction with the same number of gradient updates as offline training. `EXPLORATION_FULL_AT_STEP` renamed to `EXPLORATION_ENDS`.
- README quick start now points to the example notebooks instead of an inline training skeleton.
- `DataLoader` with `pack=True` allows empty stores at construction and on `refresh()`; `next_batch()` raises if every store is still empty.
- Example notebooks updated for `mouse-env` 0.5.0: `make_env` now creates a `SingleEnv`, `make_group_env` creates a `GroupEnv`, and `sample_random_input()` replaces `sample_random_inputs()`.
- `examples/03_train_online.ipynb` collection keeps one KV cache per env visit (`STEPS_PER_ENV` transitions), growing it incrementally and discarding it when moving to the next env; the context deque may slide independently.
- `examples/03_train_online.ipynb` collection now processes one env at a time with a single KV cache (discarded after each env's `STEPS_PER_ENV`) instead of windowing envs into `ENV_BATCH_SIZE` parallel caches; step counters now count env transitions directly.
- `examples/03_train_online.ipynb` reorganizes collection and training into separate documented sections with `collect_round` and `train_round` helpers; episode stats print after each collect round instead of a separate evaluation phase.
- `SequenceAugmenter` renamed to `Augmenter` in `mouse_core.data`.
- `load_model` now defaults to `force_download=True`, always pulling the latest checkpoint from the Hub instead of serving a cached copy.
- Online training example notebooks (`03`, `05`, `06`) now use standard ε-greedy linear decay from `1.0` to `0.0` by `EXPLORATION_ENDS`, replacing the inverted 0→1 ramp.
- `StepEmbedder` now uses `modality_fusion="sum"` or `"concat"` instead of the old `concat_modalities` boolean; the example notebooks use explicit sum fusion.
- `examples/02_train_offline.ipynb` and `examples/03_train_online.ipynb` now include final kernel shutdown cells to release all notebook-owned GPU memory after training.
- `DqnObjective`: replaced `use_episodic_reward` with an explicit `reward_key: str = "reward"` parameter; added `done_key: str = "done"` parameter (parallel to `action_key`).
- `DqnObjective`: removed `normalize_reward_mean`, `normalize_reward_std`, `normalize_reward_eps`, `normalize_reward_std_target`, `reward_scale`, and `reward_shift`.
- `DqnObjective`: discount is now computed via a vectorized gamma lookup (`gammas[done_next]`) instead of four boolean masks; the reset-frame bootstrap workaround is removed.
- `DqnObjective`: all S-1 consecutive pairs within a sampled sequence are now trained; the done-based valid-transition mask that excluded transitions from terminal states is removed.
- `StepEmbedder` now raises `ValueError` when `include_type_token=True` and `type_embedding_std` is not provided, forcing intentional configuration of the type embedding scale.
- `examples/02_train_offline.ipynb` and `examples/03_train_online.ipynb` now set `include_type_token=False` on `StepEmbedder`, keeping the summed token purely content-driven.
- `load_stores_from_hub` now snapshots matching dataset parquet shards once and loads local exact file paths in one `datasets.load_dataset("parquet", data_files=...)` call, avoiding one Hub tree/glob request per store.
- `examples/04_inference.ipynb` now separates evaluation env count from replay output count, allowing 100-env evaluation while only embedding the first 10 replay videos.
- FrozenLake training examples now use the full pretrained `Qwen/Qwen3-0.6B` backbone instead of truncating `Qwen3Backbone` with `num_layers=2`.
- `examples/03_train_online.ipynb` now uses the tuned offline baseline's training horizon, context length, batch size, learnable-token scale, and action-value head scale while keeping data collection online.

### Fixed
- `DataLoader` now snapshots both loaded source rows and newly appended rows from each `Datastore`, so replay built from Hub data plus live rollout does not silently ignore recent experience.
- `StepEmbedder` now raises when a required modality is missing from only some rows in a batch instead of silently filling those rows with default values.
- `DqnObjective` and `VecDqnObjective` now skip invalid reset-frame transitions after boundary rows and use the following reset row for boundary bootstrapping when available.
- `SpObjective` now supports `-inf` padded invalid actions in `info_q_star` while still rejecting NaN and `+inf` targets.
- `examples/04_inference.ipynb` now renders only the replay envs created with `render_mode="rgb_array"`, avoiding Gymnasium render-mode warnings from non-video evaluation envs.
- `examples/02_train_offline.ipynb` now passes AdamW beta coefficients with PyTorch's supported `betas` keyword.
- Offline / online DQN examples now pass ``grouping_field="grouping_id"`` into
  ``DqnObjective`` / ``LayerwiseDqnObjective`` so TD pairs do not cross task
  boundaries (attention was already isolated; the objective was not).

## [0.4.0] - 2026-06-25

### Added
- `push_stores_to_hub` now batches named store configs into a single Hub commit.
- `mouse_core.__version__` now exposes the installed `mouse-core` package version from package metadata.
- Added `examples/03_train_online.ipynb`, showing live environment training with epsilon-greedy action selection, `Datastore` replay buffers, `DataLoader` sampling over appended experience, DQN updates, and task-boundary policy-context resets.
- `Augmenter` now provides the public training-time augmentation path for raw `DataLoader` batches, configured by modality specs that use `field` plus an augmentation `type`. A modality `field` may name multiple fields to share the same sampled permutation and per-step mask decision, linear numeric fields use `scale_in_low`, `scale_out_low`, `scale_in_high`, and `scale_out_high` endpoint pairs to derive the reward/value affine transform, and `DataLoader(..., augmenter=augment)` runs augmentation inside the sampling path so worker processes can prepare augmented batches.
- `StepEmbedder` modality specs may now use a tuple/list `field` to encode multiple raw fields with the same modality settings. Learnable scratch modalities no longer need a fake data field; use `{"type": "learnable", "tokens": N}`.
- Notebook 01 now collects expert demonstrations using `q_star_source={"provider": "env_q_star"}` and a curriculum policy (`oracle_prob` 0 → 0.5 → 1.0 across three collection phases).
- `Encoder.forward` now returns a third value `prediction_indices [B, S]` — the absolute flat-sequence position of the prediction token for each step. `Encoder.pool_step_reprs` now takes this tensor instead of `batch_size`, enabling future variable-token-count modalities without any change to the pooling logic.

### Changed
- `push_stores_to_hub(clear=True)` now replaces the full dataset repository contents instead of only clearing dataset shard/card files.
- `DqnObjective` now uses `gamma_step` for running transitions instead of `gamma`; the example DQN configs bootstrap through all done codes by setting episode and task boundary discounts to `0.99`.
- FrozenLake examples now use deterministic 50-step episodes inside one infinite task (`episodes_per_task=0`, `is_slippery=False`, `max_episode_steps=50`) across collection, online training, and inference.
- Example notebooks now flow from dataset collection, to offline training, to online training, to inference. Offline and online training both push to the shared `mouse-example-model` Hub repo, and `examples/04_inference.ipynb` loads whichever checkpoint is currently published there.
- Modality specs now use the public key `type` instead of `embed` in both `StepEmbedder` and `Augmenter` configs.
- Expert Q-values from `mouse_envs` are now read from the environment-produced key `info_q_star`, following the `mouse-env` output contract that forwards `info["q_star"]` as `info_q_star`. `SpObjective`, `SvObjective`, and the collection notebook (`01_collect_dataset`) now use that single field.
- Example notebooks migrated from `FrozenLake-v1` to `Procedural-FrozenLake-v1` with a step penalty (`step_penalty=-0.04`) so the expert Q-table properly distinguishes shorter from longer paths.
- Example notebook 02 trains with `DqnObjective` using separate step, episode-boundary, and task-boundary discount factors. q_star labels from the curriculum are used to guide data collection but not as a direct training signal.
- Notebook 04 now runs a 20-episode success-rate evaluation before the frame-capture animation, and carries the KV-cache across episode boundaries.
- `DqnObjective` now accepts `gamma_task_terminal` and `gamma_task_truncated` parameters to set the bootstrap discount for `done==3` (task terminated) and `done==4` (task truncated) transitions separately from within-task episode boundaries.
- Objectives are now classes (`DqnObjective`, `VecDqnObjective`, `SpObjective`, `SvObjective`) instantiated with their hyperparameters and called with `(objective_data, predictions)`. The separate `*ObjectiveConfig` dataclasses and `*_objective` functions are removed.
- `EnvConfig` now requires `episodes_per_task` (number of episodes per MOUSE task) instead of `max_episode_steps`. Examples updated accordingly.
- `env.step()` and `env.sample_random_inputs()` now return a flat `list[dict]` — one dict per slot across all configs — instead of a nested `list[(list[dict], _)]` per config.
- `done` field now carries 5 codes (`0`=running, `1`=episode terminated, `2`=episode truncated, `3`=task terminated, `4`=task truncated) instead of 3; `StepEmbedder` `done` modality updated to `vocab_size=5`.
- Moved `docs/` reference documentation into the example notebooks; each notebook now explains the relevant concepts inline as it walks through them.
- Moved project logo (`mouse-core.png`) to the repo root.
- Updated README to link to examples instead of standalone doc files.

### Removed
- Removed the old tensor-level `TokenAugmenter` public API in favor of the raw sequence augmentation module.
- `StepEmbedder` removed `num_compute_tokens`; use a `{"type": "learnable", "tokens": N}` modality placed last in the list to get the same dedicated scratch/prediction token.
- `DataLoader` no longer accepts a `sampling` parameter; random windowed sampling is always used.

### Fixed
- `Model.forward` no longer calls `TokenBatch.to()` when encoder outputs are already on the target device, avoiding a spurious CUDA availability probe during CPU-only runs.
- `push_stores_to_hub` and `push_to_hub` were writing every config's parquet data to the same path (`data/train-*.parquet`) because `data_dir="data"` was passed explicitly to `DatasetDict.push_to_hub`, overriding the per-config subdirectory behaviour introduced in datasets v5. Each config now writes to its own `data/{config_name}/` directory, so multiple subsets are no longer silently overwritten by the last one pushed.
- `push_stores_to_hub` and `push_to_hub` `clear` parameter now correctly defaults to `True` (the docstring-stated default), ensuring stale parquet shards are wiped before each fresh push.
