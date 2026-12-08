# Faithfulness test (item 2): protocol

## Question
Do the evidence paths shown for a prediction reflect what the model uses? If so, removing the genes and pathways on those paths should lower the score more than removing the same number of random nodes.

## Why the test needs retraining
The random forest scores a pair from the drug and disease embeddings only. Masking gene or pathway nodes at scoring time leaves those inputs unchanged, so the drop is zero by construction. The embeddings depend on the graph, so the valid test removes the nodes from the walk graph and retrains.

## Design
1. Sample K test pairs with at least one indirect path, using a fixed seed. Start with K = 10.
2. For each pair, define the evidence nodes: the genes and pathways on its paths.
3. Retrain Node2Vec + Random Forest (seed 13) on a graph with those nodes removed, keeping all other settings.
4. Record the change in the pair's score: baseline minus masked.
5. Compare against R random control sets of the same size, drawn from genes outside the evidence. Start with R = 5.
6. Summarise per pair (evidence drop against the mean random drop) and across pairs (paired Wilcoxon, as in KG-Bench).

## Cost
Each retrain takes about 4 minutes on one CPU. The run needs 2 + K × (1 + R) = 62 fits. On one CPU core that is roughly 4 to 6 hours. With N workers it is roughly that divided by N, if RAM and cores allow.

## Decisions made
- K = 10 test pairs, R = 5 random controls per pair (author's choice).
- Run on the author's machine.
- A second baseline with seed 21 gives a noise floor, so differences from retraining alone are visible.

## Running it
From the project root, with the February and split folders in place:

    python scripts/run_faithfulness.py --k 10 --r 5 --workers 4

The GPU is not used: every fit is CPU work (walks, Word2Vec, Random Forest). Parallel `--workers` is the speed-up. Each fit needs about 2 GB of RAM, so choose workers so that workers × 2 GB fits your memory. Results are the same as a serial run.

Output: `results/faithfulness.json`, with per-pair evidence drops, random-control drops, the noise floor, and a one-sided Wilcoxon test. The run writes after every fit and can be resumed.

## Decisions needed (none outstanding)
- K (number of pairs) and R (random controls per pair).
- Whether to run here (the sandbox sometimes loses large files and kills background jobs) or on your machine.

## Limitations
- Removing nodes from the walk graph changes the graph for every pair, not only the one being tested. Random controls reduce this confound, but do not remove it.
- A significant result would show that the model's score depends on the evidence nodes. It would not show that the evidence is biologically correct.


## Outcome of the first run (K = 10, R = 5, one seed per fit)
Negative. Mean evidence drop −0.050 against random drop −0.022; one-sided Wilcoxon p = 0.86; retraining noise (0.061 mean absolute, seed 13 against seed 21) is larger than the difference between the two drops. See `docs/results.md` for the write-up.
