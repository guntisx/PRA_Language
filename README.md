# PRA-Field 0.4a — Learning to Communicate Reality

The next small experimental milestone after PRA-Field 0.1 (https://github.com/guntisx/PRA_TextWorld), PRA-Garden 0.2 (https://github.com/guntisx/PRA_PiniTree/tree/main) and PRA-Field 0.3 (https://github.com/guntisx/PRA_Village). We ask whether a **discrete communication channel** can learn to alter a listener's persistent reality, with no correct message/token labels. Not a demonstration of natural language acquisition, an LLM, or general intelligence.

## Run

* Colab: upload `PRA_Field_0_4.ipynb`, choose Runtime → Run all. CPU; no external model, data, GPU or API. NumPy and Matplotlib only.
* Local: `pip install -r requirements.txt` then `python pra_language.py --out results --seeds 55 66 77 --steps 1500`. The complete run can take roughly a minute or more depending on CPU. For development/smoke test use `--seeds 11 --steps 200 --out smoke`, not the reported protocol.
* Results: `results/results.json`, `results/results.png`, and `results/development_summary.json`. Self-tests check gradients, disjoint combinations, hard channel, probability normalization, immutable prior and symbolic oracle.

## Communication as a constraint on reality

There are six named entities and six locations, each entity occupying exactly one location. The listener maintains a persistent field R[i,j], a probability distribution over the locations j of each entity i. Speaker and listener have independent initial maps. A single witnessed location change occurs in the speaker's reality; the encoder receives the structured delta (entity and new location), extracted from the before/after fields. The listener cannot see this delta or the speaker's map. Its only information channel is **two discrete symbols, each of six possible values** (36 possible messages, at most log2(36) = 5.17 bits, fixed length). The English names in the output are human-readable diagnostics; the model sees discrete indices, not words or text embeddings.

For the path channel, a pair of learned sender distributions emits the symbols. The listener's first symbol activates a learned focus vector a across entities; the second activates a learned location vector v. The operation on the persistent field is

```
R_new[i,j] = (1 - a[i]) * R_old[i,j] + a[i] * v[j]
```

This is the sparse epistemic update analogue of the weighted reality transfer in 0.3. Unlike 0.3, the actual location vector travels through a discrete bottleneck, not directly from sender to listener. The operation supports soft beliefs (not exactly one-hot in the neural model). Token roles and the update primitive are engineered inductive biases: factorization and event extraction are supplied, not spontaneously discovered. The lexical mapping from symbols to entities/locations is not supplied. In a path, the same arbitrary symbol can mean different things in the two roles. Every model uses the same sparse-write update kernel and channel length. We isolate the semantic channel in this version: the messages are truthful, event segmentation is known, and no distrust/forgetting/ambiguity is modeled.

## Learning objective

Minimize the listener's whole-field squared reconstruction error against the desired post-report reality: apply the speaker's changed fact to the listener's existing independent reality, retain all other facts. No token sequence, word meaning, or desired symbol mapping is a target. This is supervised learning of the desired **reality update**, not unsupervised acquisition of all of reality. Training enumerates and marginalizes all 36 possible hard messages exactly to compute the gradient; it never transmits a real-valued softened symbol secretly. The decoder sees each candidate pair of discrete symbols, and the expected loss is weighted by the sender's probability for that pair. Both sender and listener parameters are jointly learned. Anneal sender softmax temperature from 1.3 to 0.45; apply identical regularizers favoring balanced token marginals and balanced usage of message pairs (0.045 and 0.25), and sharp message distributions (0.015). These code-use constraints do not specify which symbols mean what. Test uses exactly two hard integer symbols (greedy message); no hidden continuous channel; the neural receiver's updates remain soft. Accuracy compares argmax location of each row and decoded address/value.

## Ablations

* **PRA path**: factorized speaker and listener. Speaker learns separate codebook distributions for the entity and location. Listener has separate learned symbol-to-focus and symbol-to-value tables. This embodies a path-like structure, but not a predefined lexicon.
* **Joint code**: MLP encodes the whole entity-location pair into a distribution over all 36 messages, and a second MLP decodes the pair jointly into focus and value. More flexible; same message capacity and reality update kernel. It is an unconstrained finite-pair channel, NOT a Transformer or GPT model.
* **Focus listener**: MLP joint speaker, factorized path listener. Tests if compositional decoding alone is enough for systematic production.
* **Symbolic oracle**: predetermined two-symbol encoding of entity and location, achieves exact updates with no learning. A strong explicit non-neural baseline with identical channel budget; no neural superiority is claimed.
* **Stateless path**: trained path protocol but erase prior field to a uniform distribution before every report. Tests importance of persistent state, not language competence.
* **No message**: retain the initial map regardless of the reports.

## Test protocol

24 of 36 entity-location associations used in training (four for each entity and location); 12 deliberately withheld (two for each) with all elementary entities and locations seen elsewhere. Training uses single updates with randomly sampled listener priors. For each seed select the trained model on new priors for **only the seen combinations**; up to 3 independently initialized attempts, stop early when seen-map accuracy is 100% and MSE < 0.0001, else pick best exact-map accuracy then lowest MSE. All starts and metrics retained in JSON. Fresh model training data stream matched across variants; test priors identical. There is no selection on heldout combinations. The final protocol uses seeds 55, 66, 77; exploratory seeds 11, 22, 33, 44 exposed code collapse and motivated the balancing and seen-only restart procedure. `development_summary.json` retains the exploratory outcomes. The final seed set is fresh but exploratory, not preregistered.

1. Single report: held-out entity-location associations, 20 new listener priors per association per seed (720 cases across three seeds). Decode address/value; compare full categorical field; check unchanged facts separately.
2. History: 200 stories per seed, each with eight successive reports drawn solely from held-out associations, including repeated changes to the same entity. Only single reports seen in training. Listener carries forward its own field and receives 16 symbols per story. Report exact full-field accuracy at each step. No-message and stateless controls have same stories.
3. Recombination intervention: take first token from one seen association and second from another seen association with different entity and location, test decoder on the externally recombined pair. This diagnostic mixes seen and withheld target associations. It tests compositional comprehension independently of the sender's production.
4. Independent conventions: compare learned path codebooks across seeds. Learn a role-specific symbol substitution from just six paired utterances about the same grounded seen events (each entity/place represented once). Check raw and translated code equality on the 12 unseen associations, across six directed pairs of seeds. This is a retrospective **codebook matching analysis**, not a new receiver rollout or language translation model. In these runs all path codebooks are bijective, and their own listeners decoded all associations correctly.

## Results

Means across the three fresh seeds. Accuracy means exact address/value or exact set of categorical location estimates, not zero numerical probability error.

| Method | Seen associations | Unseen associations | Recombined symbols | Exact full reality after 8 held-out reports |
|---|---:|---:|---:|---:|
| PRA path | 100% | 100% | 100% | 100% |
| Joint code | 100% | 0% | 12.66% | 0% |
| Focus listener | 100% | 0% | 100% | 0% |
| Symbolic oracle | 100% | 100% | 100% | 100% |
| Path without prior reality | — | — | — | 0% |
| No message | — | — | — | 0% |

PRA path also retained 100% of unmentioned categorical facts; soft whole-field MSE on held-out single reports was about 9.47e-7. The stateless and no-message controls retained about 26.36% and 33.00% of all categorical facts at the end of eight reports. The joint code's learned compression memorizes the training relations in this split and fails systematically at recombination. Focus listener correctly interprets externally recombined symbols but the flexible speaker fails to produce the novel compositions. The path succeeds because its factorized encoder and decoder explicitly supply roles. This does **not** show that arbitrary neural architectures cannot generalize, that syntax emerged without structural bias, or that PRA outperforms GPT. The symbolic oracle is exactly correct. The learned path codebook simply reaches comparable categorical performance without predetermined symbol meanings.

Codebook alignment: mean raw held-out code match 16.67% across the independently learned conventions; after six paired grounded seen utterances, 100%. The learned languages are arbitrary permutations rather than a universal vocabulary. In one development run (seed 22, single initialization), the path got 66.67% held-out accuracy and 6% final story accuracy; the seen-only restart procedure is a material part of the final result.

## History and PiniTree

The output includes actual symbolic messages and the listener's cumulative world representation after every message. The fixed first-run example communicates `Max located_in shelter` as `z4 z4`, then later `Max located_in tree` as `z4 z0`. `z4` as address refers to Max, `z0` as value refers to tree (the literal strings are labels for learned integer codes). The entire ordered sequence updates the listener's persistent state. Reversing the same reports yields a different hypothetical final reality if an entity's location was revised; earlier field/evidence is unmodified. Temporal metadata and provenance are not learned from language. This is a minimal relation-instance path, inspired by PiniTree's navigable History (Barzdins et al., *Pini Language and PiniTree Ontology Editor: Annotation and Verbalisation for Atomised Journalism*, ESWC 2020, https://preprints.2020.eswc-conferences.org/posters_demos/paper_281.pdf).

The tentative research hypothesis: language can be an executable trajectory through a shared or communicated reality, not only an autoregressive sequence to predict. The next-token objective might be one projection of a more general bidirectional reality consistency objective, but the toy experiment does not establish that equivalence. There is no LLM training here.

## Limits and next research question

Only one typed relation (located_in) and a fixed six-entity/six-location vocabulary; role factorization, exact segmentation (two symbols per report), reliable reporter and event-to-delta extraction are provided. There is no grounded perceptual learning, unknown entity discovery, uncertain/revisionary testimony, natural-language syntax, open vocabulary, agent-chosen utterance content, multi-relation graph traversal, autoregressive sequence generation, or planning. The tiny fixed-split problem is selected to isolate systematic recombination. The complete trajectory includes timestamps/edge IDs only in the diagnostic History projection, not in the message channel. A natural next experiment would let a learnable pointer traverse a persistent graph with multiple relations and allow a receiver to infer focus and relation from the stream rather than using a predetermined two-symbol grammar; restore the learned trust/provenance of PRA-Field 0.3 and test contradictory reports.
