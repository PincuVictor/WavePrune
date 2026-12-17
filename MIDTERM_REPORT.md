# WavePrune and context length in small language models

**Preliminary results on BabyLM 2023 Strict-Small**

We trained five variants of a causal Transformer on the same 1.50-million-token sample. At four times the training context, WavePrune obtained perplexity 122.89 compared with 133.89 for standard RoPE, an 8.2% reduction in this run. WavePrune also processed fewer tokens per second on the CPU. The results motivate replication across seeds and documents.

## Research question and prior work

Does limiting each rotary channel to a single period improve next-token prediction when a decoder trained on 128 tokens receives 256 or 512 tokens? Our primary comparison pairs RoPE with WavePrune. Three additive position encodings provide baselines.

[Vaswani et al. (2017), *Attention Is All You Need*](https://arxiv.org/abs/1706.03762), injected position information into Transformer inputs using fixed sine and cosine functions. They also investigated learned position embeddings. Our sinusoidal and learned baselines test these approaches in a small causal decoder. The learned table contains only the positions encountered during training.

[Su et al. (2021), *RoFormer*](https://arxiv.org/abs/2104.09864), rotated query and key components in pairs. Their inner product depends on relative displacement because a common shift cancels out. A rotation repeats after one period, so a single pair can respond similarly to widely separated positions.

Two approaches to longer contexts illustrate different interventions. [Press et al. (2022), *Train Short, Test Long*](https://arxiv.org/abs/2108.12409), introduced ALiBi, which adds a distance penalty to attention scores and demonstrated extrapolation beyond training length. [Chen et al. (2023), *Extending Context Window of Large Language Models via Positional Interpolation*](https://arxiv.org/abs/2306.15595), rescaled positions to keep rotary angles within a familiar range during context extension. These studies motivate our length comparison. Neither method is an experimental row here.

[Du et al. (2026), *WavePrune*](https://arxiv.org/html/2610.06963v1#S3.SS1), retained each rotary pair’s contribution for at most one period. The authors report lower loss at extrapolated lengths in their pretraining experiments. We test the same masking rule at a substantially smaller scale. Their optimized kernel results are outside our scope.

[Warstadt et al. (2023), *Findings of the BabyLM Challenge*](https://aclanthology.org/2023.conll-babylm.1/), studied language learning under limited exposure using shared data budgets and linguistic evaluations. We use that corpus to control training exposure across positional methods. Our results measure next-token prediction and computational cost. They do not measure grammatical competence on the official BabyLM evaluation suite.

## Data provenance and exploratory analysis

The [2023 BabyLM organizers](https://aclanthology.org/2023.conll-babylm.1.pdf) assembled ten English sources spanning speech, dialogue, books and expository prose. They sampled large contiguous groups of lines to create splits and drew the nominal 10-million-word Strict-Small training set from the larger training corpus. Underlying contributors include the BNC Consortium, the CHILDES project, Switchboard researchers, subtitle corpus compilers and Wikipedia contributors. The [Cambridge CLIMB dataset card](https://huggingface.co/datasets/cambridge-climb/BabyLM) lists original sources, collection references and usage terms.

We retained the pinned 2023 mirror so all experiments use the same source files. [BabyLM 2026](https://babylm.github.io/) distributes a newer detoxified version. These results belong to the 2023 data. File hashes in the [run manifest](results/run.json) support reproducibility. They cannot establish that the text is free of collection biases or errors.

### Sampling

We removed filename headers and empty lines, trimmed whitespace and added a line-end token. One byte-level BPE tokenizer was fitted on training-only prefixes ending at the first complete line reaching 150,000 whitespace-delimited words per source, or at file end. For the model corpus we then kept complete lines up to 150,000 **BPE tokens** per source. Each source retains its original line order. Uniform random training windows may cross lines within a source and never cross into the next source.

| Source | Domain | Lines | Words | BPE tokens |
|---|---|---:|---:|---:|
| AO-CHILDES | Child-directed speech | 4,501 | 89,491 | 149,995 |
| Spoken BNC | Transcribed conversation | 6,142 | 90,757 | 149,942 |
| Children’s Book Test | Children’s fiction | 4,489 | 92,480 | 149,924 |
| Children’s Stories | Children’s fiction | 908 | 98,887 | 149,887 |
| Project Gutenberg | Books | 1,748 | 83,692 | 149,901 |
| OpenSubtitles | Scripted dialogue | 2,705 | 88,087 | 149,949 |
| QED | Educational subtitles | 1,648 | 89,278 | 149,995 |
| Simple English Wikipedia | Simplified encyclopedic prose | 1,878 | 71,495 | 149,902 |
| Switchboard | Telephone conversation | 2,552 | 93,892 | 149,991 |
| Wikipedia | Encyclopedic prose | 1,144 | 71,641 | 149,665 |
| **Total** | **10 sources** | **27,715** | **869,700** | **1,499,151** |

![Training sample by source](results/eda/source_distribution.png)

Equal token budgets change the source mix. For example, OpenSubtitles contributes about 10% of our training tokens, while the original corpus assigned it 30% by weight. The BNC sample occupies 6,142 lines and the children’s stories just 908 for similar token totals. This difference makes equal line counts a poor way to balance sources.

### Length, vocabulary and quality checks

The sample contains 4,674,419 characters after trimming, 65,823 distinct whitespace-delimited word forms and 1,939 observed token IDs from a 2,048-entry vocabulary. A line has a median of 22 words, a 95th percentile of 89 and a maximum of 971. Individual lines can contain several sentences or fragments. Some 1,333 lines repeat an earlier training line exactly, including short conversational expressions. We retained repetitions to preserve the input distribution.

![Distribution of words per line](results/eda/length_distribution.png)

The most frequent tokens are a comma (61,176), a period (57,079), a space followed by “the” (43,265), the line-end marker (27,715) and a space followed by “and” (24,966). The falling rank-frequency curve shows how heavily a few tokens influence accuracy. We therefore also count distinct top predictions and compare against a context-free unigram model. The [EDA summary](results/eda/eda_summary.json) lists the top 20 tokens and source counts.

![BPE frequency by rank](results/eda/zipf_curve.png)

## Experimental design

Each decoder has three pre-normalized Transformer blocks, width 96, three attention heads of width 32, feed-forward width 384, dropout 0.1 and tied input/output weights. All runs start with the same shared weights, random seed 42, window sequence and dropout seed. The learned table introduces 12,288 additional parameters. Each model took 1,600 AdamW steps with a cosine learning-rate schedule starting at 0.001, gradient clipping at norm 1 and batches of eight 128-token windows. This yields 1,638,400 next-token targets per model, sampled with replacement.

| Variant | Position information |
|---|---|
| Naive | Add the one-based index divided by 128 to one embedding channel. |
| Sinusoidal | Add fixed sine and cosine values to the input embedding. |
| Learned | Add a trainable vector for each of the 128 positions. |
| RoPE | Rotate query and key pairs with base 10,000 before taking their dot product. |
| WavePrune | Apply RoPE and suppress individual pair contributions beyond one rotation. |

For pair $c$ in a head of width $d_h$, the angular frequency is $f_c = 10000^{-2c/d_h}$. At query position $i$ and causal key position $j$, the implementation keeps that pair’s dot product only when $i-j \leq 2\pi/f_c$. It sums the retained contributions, divides by $\sqrt{d_h}$ and applies causal softmax. For example, the fastest pair contributes up to a distance of six tokens. Slower pairs can still attend farther back.

### Evaluation protocol

Each development file supplies two successive sections of 4,097 tokens. The first provides 4,096 prediction targets per source for checkpoint selection every 200 updates. The second provides another 4,096 targets per source for the final comparison. This yields 40,960 held-out targets across ten sources. The two sections have disjoint token positions but can share a document or topic. We reserved the official test data for future work.

- **Prediction quality.** Cross-entropy is the mean negative log probability of the correct next token in nats. Perplexity is its exponential, so these two values describe the same loss. Top-1 accuracy independently measures how often the highest-probability token is correct. The unigram reference uses training token counts with add-one smoothing.
- **Length extrapolation.** We regroup the same targets into nonoverlapping blocks of 128, 256 and 512 tokens within each source. Longer blocks reduce the number of context resets. The learned table has no entries after position 128.
- **Efficiency.** We report trainable parameters and median tokens per second for five forward-and-loss passes at length 128 after warm-up, using six CPU threads on a Ryzen 7 3700X. Timing excludes top-1 computation. The dense implementation computes products before masking, so the timings describe this code on this CPU.

## Results

All five models reached their lowest recorded selection loss at step 1,600. The table uses the second development partition. Loss, top-1 accuracy, number of distinct top predictions and throughput refer to length 128. Lower loss and perplexity are better. Higher accuracy and throughput are better. The number of distinct predictions is a diagnostic.

| Model | Step | Params | Loss | PPL 128 | PPL 256 | PPL 512 | Top-1 | Distinct | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive | 1600 | 532,320 | 5.1239 | 168.00 | 174.65 | 259.60 | 12.63% | 152 | 110,898 |
| Sinusoidal | 1600 | 532,320 | 5.7399 | 311.03 | 566.04 | 681.35 | 7.39% | 16 | 112,525 |
| Learned | 1600 | 544,608 | 5.0793 | 160.67 | N/A | N/A | 12.57% | 163 | 116,790 |
| RoPE | 1600 | 532,320 | 4.8551 | 128.40 | 128.95 | 133.89 | 15.26% | 258 | 94,054 |
| WavePrune | 1600 | 532,320 | 4.8148 | 123.32 | 122.41 | 122.89 | 15.67% | 294 | 67,968 |

The unigram reference achieved **538.09 perplexity and 3.47% accuracy**. All five decoders improved on both measures. WavePrune predicted 294 distinct tokens as its most likely continuation and reached 15.67% accuracy, compared with 15.26% for RoPE. The learned model had lower perplexity than the naive baseline but slightly lower accuracy. These measures reward different aspects of the predictive distribution.

![Training curves](results/figures/train_loss_curves.png)
![Validation curves](results/figures/val_loss_curves.png)

The sinusoidal model learned slowly and made only 16 distinct top predictions. Its fixed sinusoids have amplitude one, while token embeddings start with standard deviation 0.02. This scale difference may have made optimization harder. A controlled rescaling experiment is needed to test that explanation. The naive index also exceeds its training range at longer lengths.

![Held-out development perplexity](results/figures/ppl_comparison.png)

From 128 to 512 tokens, RoPE perplexity rose by 5.50 points while WavePrune perplexity fell by 0.43. WavePrune already had a 5.07-point advantage at 128 tokens. The gap grew to 11.00 points at 512, so only part of the observed difference emerged at longer lengths. Differences use [unrounded scores](results/figures/metrics.json). The dense WavePrune implementation processed about 28% fewer tokens per second than RoPE at length 128. The complete training and primary evaluation run took 324 seconds on CPU.

### Does the result hold for the same final tokens?

We ran an additional comparison on the final 128 targets of every 512-token block. We supplied the last 128, 256 or 512 input tokens and scored exactly the same 10,240 targets each time. This isolates predictions that can receive extra context and excludes early positions shared by all three block lengths.

| Model | 128 input tokens | 256 input tokens | 512 input tokens |
|---|---:|---:|---:|
| RoPE | 126.49 | 128.02 | 139.71 |
| WavePrune | 122.09 | 120.35 | 122.44 |

At 512 input tokens, WavePrune had lower perplexity on these targets in [all ten sources](results/figures/matched_suffix.csv). Its own perplexity was slightly higher at 512 than at 128 in this check. The evidence therefore supports greater stability under longer inputs in this run. Whether the model actually uses information hundreds of tokens back remains open.

## Limitations and next steps

All models used one random seed and a common optimization budget. Sampling prefixes with equal token quotas supports a controlled comparison but changes the benchmark distribution and may overrepresent particular topics. Preserving source order improves continuity, though a window can still contain unrelated documents. The adjacent development partitions also limit independence. We cannot infer a general advantage for WavePrune or explain the gap mechanistically from this experiment alone.

The next experiments will repeat the paired RoPE and WavePrune runs across seeds, test document-preserving samples and evaluate on an untouched test split. A distance-controlled retrieval task could distinguish resistance to distracting context from effective long-range recall. A linguistic minimal-pair evaluation would extend the comparison beyond next-token prediction.

## Reproducibility

The [reproduction guide](README.md) contains the environment, commands, data revision and verification instructions. The [training configuration](configs/default.yaml), [model comparison](results/figures/summary_table.md) and [matched-context script](compare_context.py) document the exact experiment.
