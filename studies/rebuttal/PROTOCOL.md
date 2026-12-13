# Frozen revision protocol — 6 November 2026

This protocol is recorded before new outcome measurements. Original submitted artifacts are retained in ../../../submitted. Any amendment must state its reason and retain prior outcomes.

## Matched extraction

Cohort: the nine submitted comparison checkpoints, A5, A6, A7, seeds 12301–12303. No selection by new performance.

Separate access conditions: operator recovery reads the first transport's token matrices and initial state; state clustering reads trajectories of that same transport; tolerant observation extraction reads network predictions. The first two share the same eight dimensional state. Access differences are reported, not called identical access.

Use fixed independent random short-word streams: structure training seed 2026110601 (1,024 words of length 128); output naming seed 2026110602 (2,048 words of length 128); selection seed 2026110603 (256 words of length 128); test seed 2026110604 (64 words each at 128, 2,048 and 32,768). Only structure words and unlabelled state trajectories determine clustering. No ground truth, task order or task transition table selects a structure.

Operator candidates: the submitted 30 tolerances in [1e-6,1], a cap of 8,192 states, and the existing consistency check. Hidden-state candidates: Euclidean leader estimates at radii .025,.05,.1,.2,.4,.8, capped at 4,096, determine candidate cluster counts without task labels; each unique count is fitted by standard k-means++ (three initialisations, at most 100 iterations) on at most 65,536 evenly sampled training states. Include leader-initialised Lloyd refinement as a generous state clustering control. Transitions are the most frequent observed successors for each cluster and symbol, as in Wang et al. (2018), adapted from a binary acceptor to a Moore machine. Missing transitions remain flagged and cannot earn a certificate. No minimisation may rescue an erroneous output trajectory; optional output-preserving minimisation is reported separately. The source implementation will be identified as a reimplementation, not a reproduction of unpublished author code.

For every frozen candidate, construct a readout by majority vote of network outputs on the shared naming words. Select the smallest complete machine within .002 of that method's best agreement with the network on the shared selection words; also report the strict .999 agreement rule. All candidate structures and selection decisions are written before task labels are evaluated. Afterwards, independently name each frozen state using the same short ground truth naming words for every method. Report both readouts, naming coverage, transition completeness, task accuracy, exact reachable-pair verification, and whether any candidate could pass. Verification checks outputs for every reachable pair of extracted and task states, so harmless state splitting is permitted. A wrong state count alone is not failure. Ground truth never repairs transitions or selects a candidate.

Repeat the existing tolerant observation method with its expanded rho grid (.02,.05,.1,.2,.3,.4,.5,.6) and confidence gate zero. Keep its intrinsic candidate construction and report its extra queries and lack of an equivalence-query loop. Apply the shared naming, selection and verification protocol to its structures. Do not claim this tests all active learning methods.

Run a small positive-control/unit-test suite, then one A5 feasibility pilot before all nine. Resource-driven changes must be recorded before remaining runs, preserving the pilot. Record checkpoint, protocol and source hashes, time and query counts. Report all models, including failures.

## Mechanism intervention

Prespecified cohort: A5 and S5, seeds 12311,12312,12313 (six submitted checkpoints). The prior A5/12311 intervention is an already observed case; the other five are new replication cases. Use eta = 0,.5,1,2. Hold the initial state, recovered finite action, nearest-orbit readout and paired input words fixed within each checkpoint. Report polar correction at eta=1 and distinguish transport readout from the full neural decoder.

Construct an exact orthogonal realisation from the recovered signed permutation action by averaging its frame Gram matrix over the finite action and retaining its invariant subspace at the submitted rank. Align to the learned frame by orthogonal Procrustes. Check invariance, orthogonality, orbit consistency and eta=1 reconstruction before measurements. If this fails, retain the failure rather than replace the checkpoint. Keep both the submitted A5 construction and this general construction for a parity check on the original case.

For each arm, predict mean squared state deviation before simulation using conditional moment recursion, then evaluate 256 paired random words at lengths 16 through 32,768 (powers of two), seed 20260922. The failure horizon is the first sampled length with transport accuracy below .9 and is right censored beyond the final length. Do not fit or claim a universal defect-to-classification-horizon law. Report each seed and family and uncertainty of simulated MSE. Compare predictions to the original short-length diffusion approximation and a zero-error baseline where meaningful.

Distribution control on the frozen A5/12311 and S5/12311 checkpoints: repeat the prediction and simulation for a fixed nonuniform iid symbol distribution proportional to [1,2,...,alphabet size], using the distribution as input to the recursion without fitted parameters. Check a deterministic repeated nonempty relation found by breadth-first search in the extracted finite action, using matrix powers for the exact continuous prediction. These distinguish a general propagation calculation from an assumed random walk. Report meaningful disagreement rather than recalibrate on test rollouts.

## Recovery boundaries and presentation

Search for the original three fitted A5 x Z7 and partial-reset checkpoints. If available, attempt the codebook route on the former and diagnose information retained in transport versus full-network state on the latter. If unavailable, explicitly report missing artifacts; any regenerated model is a new run with its own provenance. Do not silently substitute other training runs.

Correct known manuscript errors (0/9 certify; sensitivity failures are not deliberate negative controls; 33 reset-related runs include 29 counter/bit and four random DFAs; remove undefined PD SSM acronym). Cite prior long-horizon automata extraction. Explain the finite-verification induction plainly. Keep original negative results and limit claims to the exported machine and tested representation families. Draft factual reviewer responses. The reviewer's requested unaided personal account remains the author's own contribution.
