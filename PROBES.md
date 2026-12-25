# Link-370 without further training

Run `probe_link.py --out /tmp/link370-test` in the training environment on rigga
before removing the permanent checkpoint. Use a fresh output directory each time.
GPU 1 holds the teacher, 2 Run15 and 3 the final checkpoint. The adapter and
calibration records come from the original run. The script runs local model
code from the three trusted checkpoints. No network service, optimizer, weight
update or generation is involved.

## Paired observations

* `paired.jsonl` contains one row per response. Each model sees the same prefixes.
  The script samples up to 32 positions per response, scores the observed token
  from its preceding position and evaluates Link at the observed position.
  Summary means weight each response equally. Intervals use a paired bootstrap
  over responses for groups with at least 20 examples. They exclude training
  seed variation.
* `cal_val` is sampled from Run15 responses used for transport validation.
  Prompts can overlap training. NLL here measures imitation of Run15. The
  six examples each of chat, math and code use fixed authored answers. Compare
  changes within groups. These examples cannot establish OOD generalization or
  free generation quality. Supply more with `--tasks tasks.json`, e.g.
  `{"logic":[["Ile dni ma tydzień?", "Tydzień ma siedem dni."]]}`.
* KL is exact student-to-teacher KL over shared tokenizer IDs in nats at
  temperature one. Forward KL reverses direction. Top16 uses each student's
  own support, fixed16 always uses Run15's support. Both renormalize. Teacher
  mass reports how much probability that student's 16 choices cover. Falling
  top16 alongside rising full KL warrants investigating ignored probability.
  The support comes from local logits and can differ from SGLang.
* Swap exchanges only the output head. Compare final swap NLL with final NLL
  to test the old readout on the new body. Compare base swap with base to
  test the new readout on the old body. Final normalization stays with the body.
* `vocab.jsonl` uses random non-special anchors with exact top-ten cosine neighbors
  among non-special vocabulary entries. CKA compares centered Gram matrices of
  unit rows. Rank PR is the participation ratio of the centered Gram. Shuffle
  shifts teacher anchor identities. Similarity here does not establish semantic accuracy.

## Mechanism probes

* `layers.jsonl` stores per-block measures. For a fixed token and student layer,
  rotate teacher vectors into student coordinates, normalize each, then take
  their conditional transport-weighted mean. Its length is the maximum possible
  weighted global cosine for any unit student direction. Room is this bound
  minus observed cosine. This bound excludes channel and norm terms. Uncorrelated
  is the RMS length under independent isotropic directions. Shifted cosine
  cyclically shifts the selected positions within a response.
* For the first `--edges` examples per group, coherence divides the norm of
  the weighted gradient sum by the weighted sum of norms at the PCA projection.
  Negative mass is the conditional probability of a negative gradient dot
  product for two distinct edges drawn from this plan row. These probes include
  global, channel and norm terms. They test local cancellation.
* `gradients.jsonl` uses up to `--grad` short responses per group (at most
  512 total and 96 response tokens). It compares both objectives across the
  full response at input embeddings (site 0) and each block output. The VJPs
  include downstream paths. A negative cosine indicates local opposition.
  This cannot measure AdamW parameter updates. Use `--grad 0 --edges 0` for
  forward only. Unset parameter gradients stay unset throughout.

## Temperature and positional alignment

Pass `--temperature-test --cal 128 --grad 0 --edges 0` to fit a single
student temperature per checkpoint by minimum mean forward KL on even
calibration indices, then evaluate on odd indices and authored continuations.
Teacher temperature stays at one. This changes neither weights nor prefixes.
The full grid is in temperature.jsonl. Compare both calibrated models, plus
their T=1 baselines. This diagnostic cannot predict free-running scores.

The specific metric subtracts the mean cosine over all mismatched pairs
within the same response from matched cosine. Single-position responses
are excluded from this contrast. It tests position specificity including
lexical and positional effects. It cannot isolate reasoning.

## Decoder parameter gradients

Use `--weight-blocks 1 8 16 --grad 8 --cal 128` to run only this diagnostic.
Each group uses the first up to eight short sequences (length at most 384,
response at most 96). For each checkpoint and block separately, autograd
computes two matrix gradients on identical prefixes, summed in FP32 before
dividing by response token count. The router is frozen. No optimizer runs.
The input embeddings, head, biases and normalization vectors are excluded.
The weights.jsonl records include matrix and aggregate results. The ratio is
the Link norm divided by the weighted OPD norm. cos_opd_xK compares OPD
with OPD + K times Link. This local calculation cannot predict AdamW updates
or the generalization of a new run.

## Frozen Link-50 readout

Run `probe_readout.py --download --fit 256 --cal 128 --positions 32 --out /tmp/readout-50`.
Use a fresh output directory. The script prefers local step 50, then rolling
step 50, then the public Link-50 archive if requested. It stores any download
in the Link project HF cache and checks the local upload receipt if available.
Only use trusted checkpoints, as the script executes their custom model code.

Fit maps Link-50 to Run15 after final normalization, immediately before the
language head. Rotation is orthogonal Procrustes without rescaling. Shift
matches means only. Centered matches both means and centered orientation.
Last replaces the final decoder block with its Run15 counterpart in memory.
Embed supplies the original embedding vectors. Both combines those changes.
Head and final norm weights must agree between students at loaded precision.

All scores are at predictor positions t-1 for token t. The map uses the fit
split of the old adapter and excludes identical evaluation prompts. Neither
split is guaranteed unseen during distillation. Each response contributes
one mean. Base KL is KL(Run15 || variant), teacher KL is KL(teacher || variant),
reverse KL is KL(variant || teacher), in nats. Logit drift is centered RMS
difference from Run15. Hidden cosine is relative to Run15, pre_cos before
final normalization. No free generation or model parameter updates occur.
Lower base KL alone only shows recovery of the original distribution.
Inspect teacher KL and reference NLL separately, then test promising changes
on generated answers. Calibration NLL favors Run15 by construction.

## Link-50 sweep

Use `probe_readout.py --sweep --download --cal 32 --positions 32 --out /tmp/link50-sweep`.
The same three checkpoints load once. The Link GPU also holds a copy of the
Run15 blocks. Each of 61 interventions starts from Link-50 with its original
embedding. Blocks include their internal norms. Attention and MLP replacements
exclude block norms. MLP includes the router and experts. Each row of sweep.jsonl
contains all variants for one response, including two baselines. Bootstrap
intervals are pointwise. The calibration responses may overlap training.

Spectra use all tokenizer IDs, centered across rows. The unit_rows variant
normalizes before centering. Head uses raw rows. Head_gain multiplies columns
by final norm gains, operating on RMS-normalized inputs. Energy is the cumulative
squared singular value fraction. PCA coverage is the fraction of head_gain
energy in the final block's hidden or delta PCA basis. The isotropic reference
is projection width divided by model width. Drift and output_drift give the
fraction of observed change and its logit energy along the same directions
on calibration positions, using unit-length inputs for head_gain.
Projection.json separately subtracts the hidden PCA component of the change
before final RMSNorm and recomputes centered logit energy relative to Run15.
This ratio can exceed one. Results are saved in results.md.

## D7. Component probes on cached Run15 responses

Run `python -u probe_components.py --download --out /tmp/components-01`
with the original adapter directory available. Devices 1, 2, 3 and 4 host the
teacher, Run15, Link50 and scratch tensors respectively. B runs first, then A
and C. Only B needs Link50. The optional download uses the existing HF cache
and checks the saved publication receipt when available. Model code must be
trusted. All outputs go into a new directory. No serving process is required.

* B uses up to 64 validation responses and their recorded positions. For each
  attention and FFN module, natural = Link50 output minus Run15 output.
  Fixed = Link50 output with the original Run15 module input minus Run15 output.
  Input = natural minus fixed. Replay includes all prefix tokens and bypasses
  differences in the normalization preceding each module. B.jsonl records
  the cosine of attention and FFN changes and the norm of their sum divided by
  the sum of norms, both pooled and per token. Zero vectors give zero by
  convention. The three mode files average responses by layer in depth order.
  Token tables use centered cosine Gram alignment and off-diagonal RMSE
  on 1024 shared non-special IDs. No matching of individual experts is assumed.
* A fits four separate PCA bases, alignments, channel permutations and
  balanced plans for block outputs, block deltas, attention writes and
  aggregate FFN writes. Fit and val default to the full saved splits. The
  original activation and weight signature sources are retained for all four.
  Validation contributes to plan selection. It is not an independent test.
  plans.json contains all layers. A.json summarizes plan-weighted similarities,
  mean explained variance, effective links and pairwise plan overlap.
  Ceiling, room, coherence and negative gradient mass average the first
  eight shuffled validation responses and all student layers equally.
  edges.json gives those observations separately. components.pt has a
  diagnostic format and is kept separate from the training adapter.
* C uses Run15 and the teacher. Two disjoint batches alternate through the
  shuffled short validation responses, four each, up to 256 total and 96
  response tokens. All response tokens contribute. C.jsonl contains full
  gradient norms and cosine matrices per batch and pooled by token count
  for selected decoder matrices, excluding router weights and norms. Stability
  is the cosine between batches. Null indicates a zero norm. Each geometric
  objective has unit weight and a log-norm coefficient of 0.1. Top16 uses
  reverse KL renormalized on the student's support at the preceding position.
  Local attention and FFN differentiate only their own layer loss with respect
  to that module's parameters, equivalent to detaching its input for untied
  blocks. Global objectives include downstream paths. The endpoint comparison
  uses the union of active IDs and anchors against the same anchors, with
  gradients through both sides of the student's cosine Gram matrix. Head
  gradients use FP32 outer products. Embedding and head are treated separately.
  The two loss scales differ. Use `--stages C --reuse /tmp/components-01`
  with a fresh output directory to repeat C without recalibration.

settings.json records IDs and settings. results.md collects summaries. No
optimizer step, generation or Łodyga evaluation occurs.

## D8. Gradient noise on cached sequences

Run `python -u probe_noise.py --reuse "$DIAG7" --out "$DIAG8"` with a fresh
destination. D7 supplies components.pt. Only the teacher and Run15 are loaded.
D8 samples 128 validation records without replacement and uses all response
positions. Decoder objectives and groups follow D7C. This excludes the separate
token table probe. The same coordinates are used for every response and loss.
Within each matrix of N entries a uniform sample of k entries is scaled by
sqrt(N/k) to estimate inner products. Ratios and cosines remain approximate.
CPU storage for samples is 128 × 7 × 8192 × 4 bytes per full-size matrix.
Only settings, metrics and summaries are written.

For response i let s_i be the gradient summed over its L_i response tokens.
The pooled gradient is g = sum(s_i)/sum(L_i). Estimate squared signal by the
mean inner product over distinct response pairs divided by mean(L)^2.
Estimate noise by sum(||s_i - L_i g||²) / ((n-1) mean(L)^2), a linearized
estimate for the token-weighted mean. GNS is noise divided by signal in
response units. Nonpositive signal gives null. This is a local proxy for a
batch scale, not a measured optimum for AdamW or pipeline throughput.

Each shuffle pairs disjoint batches and measures cosine of summed gradients.
Partitions reuse the same data. The 10th and 90th percentiles in noise.json
describe pair dispersion, not independent confidence bounds. results.md also
contains the pooled cross-objective cosine matrices. Zero gradient paths have
undefined cosine. Compare groups separately, especially routed experts.

### D8 pooled decoder loss comparison

Run `python probe_mix.py "$DIAG8/noise.json"`. The default sweep multiplies three
reference coefficients by 0.1, 0.3 and 1 while keeping Top16 at 1. Each reference
is the median pooled Top16-to-term norm ratio across blocks for hidden,
attention matrices for attention, and dense, shared and routed matrices for
local FFN. Use `--weights H A LOCAL_FFN` for one custom comparison.
The calculation uses the pooled Gram matrix. It excludes the token tables,
optimizer, clipping and batch variability. It does not estimate quality.

## D9–D11 · Full-width relational probes

Run from the repo with the trainer Python and idle GPUs. No services,
optimizer, new sampling or D7 adapter required.

```bash
ROOT=/media/nvme_2tb/maked/poziomka_link
DIAG="$ROOT/diagnostics-v03-$(date +%Y%m%d-%H%M%S)"
/media/nvme_2tb/maked/poziomka_oprd_bridge/.venv-train/bin/python -u probe_v03.py \
  --adapter "$ROOT/adapter" --out "$DIAG" --devices cuda:1 cuda:2 \
  --center 256 --bank 32 --anchors 128 --plan 32 --responses 64 \
  --blocks 1 8 16 --coordinates 8192
cat "$DIAG/results.md"
```

Optional `--compare /path/to/step_00100 --compare-device cuda:3` adds a
second same-architecture student to D9 only. It recomputes that model's
reference features using the same token positions and reuses Run15 plans.
The comparison uses fixed Run15 continuations. Only Run15 is on policy.
Override the four short OOD sets via `--tasks` using a JSON object mapping
domain names to lists of [prompt, reference answer] pairs.

* D9 uses disjoint conversations for means, frozen anchors, depth fitting and
  validation. All response positions are included. With default settings,
  the 1024 most common token IDs receive a conditional mean shrunk toward
  the site mean by eight pseudo-observations. Other IDs use the site mean.
  Within computes the upper triangle of the centered cosine Gram in one
  response. Raw and conditional use centered and token-conditioned cosine
  against fixed token anchors. Pool sizes 4, 16, 64 and 0 (whole response)
  average conditional vectors before normalization. Multi averages the five
  MSEs including individual tokens. This bank stays frozen for the probes.
* Each term chooses a hard contiguous depth partition by dynamic programming.
  State terms use interval endpoints. Attention and FFN separately sum the
  changes in conditional anchor similarities over each interval. Post-attention
  residuals come from the input to post_attention_layernorm when available,
  otherwise from additive attention. Sites have their own reference vectors.
  FFN includes the entire MoE contribution. Gradients propagate upstream.
* In results.md, Fit MSE evaluates fitted boundaries on held-out examples,
  Uniform uses equal-depth rounding, Shifted permutes reference columns
  (pair entries for within). Compare columns within a term. Alignment JSON
  stores per-response rows in that order plus cosine. Linear CKA and top-10
  anchor overlap are scalar controls using raw boundaries, skipping singleton
  responses. CKA includes the diagonal and can be inflated on short sequences.
* D10 uses token-weighted response gradients. Power uses alpha 10 with
  recomputed Run15 log probabilities. Top16 uses recomputed student support.
  Sketches, GNS and disjoint batch stability follow D8. Undefined estimates
  are printed as dashes. GNS is conditional on the fixed bank and plans.
* D11 compares pooled Run15 gradients against the forward KL (teacher to
  student) and reference NLL gradients for each OOD set on identical sampled
  weight coordinates. Positive cosine predicts a local descent direction
  for that parameter group. Source even/odd splits in gradients.json check
  sensitivity to the sampled responses. This estimates first-order transfer,
  not an AdamW step or a benchmark score. There are only six references per
  default domain. Settings, reference positions and partitions are saved.

## D12–D15 · Transfer and reversible step

Run from the repo with the D9 directory and its original adapter available.

```bash
python -u probe_transfer.py --d9 "$DIAG9" --out "$DIAG12" --devices cuda:1 cuda:2 --svd-device cuda:3 --batch 16 --lr 5e-6 --weight 0.1
```

D9 supplies source IDs, partitions, anchor positions and original OOD rows.
Rebuild means and anchor vectors from frozen models. Append block 5 after
the original blocks to preserve sampled coordinate order. Each domain has
32 additional dev prompts and 16 test prompts with distinct inputs but shared
templates. Treat bootstrap intervals as conditional on these short references.

* D12 sums full attention matrix gradients in FP32 before SVD, separately
  for raw, conditional, pool0, attention, Power and Top16. Energy fractions
  use squared singular values. Remove k directions per source matrix, then
  concatenate matrices for cosine with unmodified target gradients. Compare
  full k=0 with sampled k=0. See spectrum.json.
* D13 compares global backward with fixed nonoverlapping groups of 4, 2 and
  1 blocks (@4, @2, @1) on five anchor objectives. Truncate at group inputs
  including the incoming term of attention flow. Blocks 8 and 16 end windows.
  Power and Top16 remain global. D13 and D14 use D10 coordinate sketches.
* D14 uses raw depth boundaries for all six response Gram losses. G is
  cosine similarity of uncentered states. Compare G, double-centered C,
  spectral powers of C/T + 0.0001 I, row KL without diagonal at temperature
  0.1, and half squared distance of unit Frobenius C (1 − CKA for nonzero
  C). Singleton responses contribute zero. Spectral VJP uses divided
  differences with the derivative at the midpoint for near ties.
* D15 selects one D13 and one D14 objective by mean dev gradient cosine
  over blocks, domains and both metrics. Compare each alone, Power alone,
  and Power + weight × objective. Use the first batch responses of D9.
  Per-response backward with FP32 CPU accumulation, frozen routers, clip 1,
  fresh AdamW, epsilon 1e-8, zero decay. Restore and verify weights after
  each candidate. BF16 rounding and a single update limit sensitivity.
  Negative test deltas indicate lower teacher-to-student KL or reference
  NLL. baseline.json and steps.json store per-response means in that order.
  No checkpoint, generation or optimizer state is saved.

## D16–D19 · Full attention gradients and whitening

```bash
python -u probe_rank.py --d9 "$DIAG9" --d12 "$DIAG12" --out "$DIAG16" --devices cuda:1 cuda:2 --work cuda:3 --batch 16 --lr 5e-6 --ridge 0.1
```

* D16 splits Bailing's contiguous Q, K, V row ranges using actual GQA
  counts. O is the dense output projection. Head indices follow rows in
  Q/K/V and columns in O. full.json stores the eight largest shares per
  axis and zero-based indices for each projection. PR uses squared
  singular values. A zero matrix has undefined PR.
* D17 aggregates every coordinate in attention projections of the D12
  blocks over the D9 source responses. Cosines compare concatenated
  matrices to pooled D12 dev gradients. The all row covers these selected
  attention matrices only. Local objectives detach between every pair of
  blocks. CKA and Power propagate globally. Mixtures use equal scalar
  weights. D17 averages pooled component gradients in FP32.
* D18 records clipped gradients, fresh AdamW master deltas and rounded
  weight deltas for the same projections on the first 16 responses by
  default. The update covers the whole student except routers. Pure
  representation terms bypass the output head. Changed percentages use
  parameters receiving gradients. Each candidate starts from Run15.
* D19 estimates population covariance of token-conditioned residuals on
  D9 means rows, per matched site and model. Subtract the residual mean,
  regularize by ridge times average variance, and apply inverse Cholesky
  to both responses and the same 128 anchor vectors before normalization.
  This preserves width and gives the same cosines as symmetric whitening.
  White terms keep their respective D9 partitions. The test reuses D15
  templates and prompts. Deltas and paired intervals are exploratory.
  Negative deltas mean lower loss. No rollout or checkpoint writes.
