# Train a million-parameter character model

[gpt.vey](../examples/gpt.vey) learns the next character in a short harbor journal. [generate.vey](../examples/generate.vey) loads its weights and extends a prompt one character at a time. Both examples run locally on the CPU.

## Train and sample

From the project directory, choose an unused checkpoint filename. The first command reads the included [corpus](../examples/corpus.txt) and saves the learned parameters as JSON. The second command needs only the checkpoint.

```sh
python -m veyra --seed 0 --allow-read --save harbor.json examples/gpt.vey
python -m veyra --seed 0 --load harbor.json examples/generate.vey
```

Edit `prompt` in the generation script to try a different beginning. Supply at least 16 characters using lowercase English letters, spaces and newlines. Generation uses the most recent 16 characters to predict the next one, then slides the window forward. The `temperature` setting starts at 0.65. Lower positive values favor more predictable continuations. Increase it to explore less likely characters.

## What gets trained

The decoder has two transformer blocks. Each starts with layer normalization and four attention heads of width 50. A causal mask keeps later characters out of earlier predictions. The feed-forward layer expands each 200-component vector to 832 components, applies ReLU and projects back to 200. Residual connections add each sublayer's output to its input.

| Trainable weights | Calculation | Count |
| --- | ---: | ---: |
| Character embeddings | 28 × 200 | 5,600 |
| Position embeddings | 16 × 200 | 3,200 |
| Query, key, value and output projections | 2 × 4 × 200 × 200 | 320,000 |
| Feed-forward projections | 2 × 2 × 200 × 832 | 665,600 |
| Character readout | 200 × 28 | 5,600 |
| **Total** | | **1,000,000** |

The readout has separate weights from the character embeddings. The projections omit biases and layer normalization has no learned scale or shift. The two scripts share the same model definitions. If you change the architecture, update both scripts and retrain.

## How to read the losses

The first 1,725 characters form the training set. Each update samples four windows of length 16 and predicts the following character at every position. The 240 Adam updates therefore cover 15,360 target positions with repetition. The learning rate follows a cosine schedule from 0.0018 toward 0.0002.

The last 257 characters form a separate paragraph. Evaluation scores its 256 next-character targets in 16 windows, resetting the context between windows. Lower cross-entropy means the model assigned more probability to the observed characters. The periodic batch losses use changing training examples. Compare the two validation losses to measure progress on the same text.

## What happened in a local run

With seed 0 on an Apple Silicon CPU, the default script reduced validation cross-entropy from **3.3554 to 1.1073 nats per character**. Training and writing the 22.3 MB JSON checkpoint took about 2.1 seconds on this machine. Hardware, numerical libraries and system load can change timings and exact outputs.

Here are the first two lines produced with the default prompt and sampling settings, including the original spelling.

```text
at dawn the wind sail
at night the boat folos the whaill
```

The model learned some patterns in the journal, including repeated openings and line breaks. It still invents words and loses track of sentences. With a million weights and fewer than two thousand training characters, memorization is easy. The validation paragraph uses familiar words and sentence forms, so its loss says little about performance on unrelated writing.

**Try a longer run.** In a copy of `gpt.vey` beside the corpus, change `let steps = 240` to `let steps = 600` and the last argument of `randint` from 4 to 8. Use a different checkpoint name when training and sampling. This experiment lowered validation loss to 0.6959 on the same paragraph. It produced the following opening lines.

```text
at dawn the wind shakes the bay
at dusk the keeper oopens the bay
```

The two runs used the same validation text. For an independent estimate after tuning, score a new passage that played no part in choosing the settings.
