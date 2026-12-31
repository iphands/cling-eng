# The models

| | large | small |
|---|---|---|
| published as | `CohereLabs/cohere-transcribe-2.0` | `CohereLabs/cohere-transcribe-2.0-nano` |
| licence of the weights | Apache 2.0 | Apache 2.0 |
| file | 4.3 GB, bf16 | 0.9 GB, bf16 |
| encoder: width `D`, layers | 1280, 48 | 768, 24 |
| encoder: feed-forward `F = 3 D`, heads × size | 3840, 8 × 160 | 2304, 8 × 96 |
| decoder: width, layers, feed-forward | 1024, 8, 3072 | 1024, 4, 3072 |
| decoder: heads that ask, heads of keys and values, size | 8, 4, 128 | same |
| layer that the word boundary head listens to | 24 | 18 |
| layer that the letter head listens to | 8 | 8 |
| work for 1 s of sound in the encoder | 24.6 GMAC | 4.4 GMAC |
| work for one token in the decoder | 152 MMAC | 85 MMAC |

97% of the encoder's work is matrix products with fixed weights.

Take the sizes from `config.json` into a `Config` struct and check them against the tensors. Only these two are *supported*, but the code should work for any
sizes that meet the conditions below, so that tests can use a tiny made-up model ([testing.md](testing.md)):

- outputs and inputs of every product divide by 4; inputs also by 32 (quarters in whole steps of 8);
- `D` is a multiple of 32 (the letter head is read 32 at a time), a head's size is even;
- 24 frames in a panel, 256 channels in the first convolutions, vocabulary of 16,384 and 14,965 letter pieces can stay constants if that is much quicker. Measure first.

## The file

`model.safetensors`: 8 bytes with the length of the header (little-endian), the header (JSON), the data. Tensors are `BF16` (the upper half of an `f32`), apart from
`num_batches_tracked` (`I64`), which isn't used. **Nothing guarantees that tensor data is aligned to 2 bytes**: read it as bytes (`Bf16` is `[u8; 2]`).
Treat the file as hostile: check every offset, length and shape before using it.

**Read it, don't map it.** Each thread reads the rows that it packs next, some 100 KB at a time, into a buffer of its own. On the target, with the file in memory, the large model loads in 1.0 to 1.4 s and the small one in 0.2 s. Mapped it took 1.5 to 1.7 s and 0.35 s, for all
the page faults; it needed `unsafe`, and a file cut short by somebody else meanwhile would have stopped the program.

The letter head stays as it is in the file, a row per label: only the few labels of a recording are ever read, and its 14,965 rows don't divide by 4.

### Names

**Two sets of names exist**, and the engine has to take both:

- as published by Cohere: `encoder.…`, `transf_decoder.…`, `aux_ctc.…`
- as saved by `transformers`, so for fine-tuned models: `model.encoder.…`, `model.transf_decoder.…`, `aux_ctc.…`

They are the same apart from `model.` in front; the published file has two more, `preprocessor.featurizer.fb` and `.window`, which aren't needed. The shapes are all the same.
Strip a leading `model.` when reading the header and forget about it. (The C engine takes only the second set. The copy in `vendor/` was changed to take both.)

`i` counts layers. Shapes are [outputs, inputs].

| Tensor | Shape |
|---|---|
| `encoder.pre_encode.conv.{0,2,3,5,6}.weight` / `.bias` | [256, 1, 3, 3] for 0, 2, 5; [256, 256, 1, 1] for 3 and 6; [256] |
| `encoder.pre_encode.out.weight` / `.bias` | [D, 4096], [D] |
| `encoder.layers.i.norm_feed_forward{1,2}.weight` | [D] |
| `encoder.layers.i.feed_forward{1,2}.{gate,up}_proj.weight` / `.bias` | [F, D], [F] |
| `encoder.layers.i.feed_forward{1,2}.down_proj.weight` / `.bias` | [D, F], [D] |
| `encoder.layers.i.norm_self_att.weight` | [D] |
| `encoder.layers.i.self_attn.linear_{q,k,v}.weight` (no bias) | [D, D] |
| `encoder.layers.i.self_attn.{q,k}_norm.weight` | [head size] |
| `encoder.layers.i.self_attn.linear_out.weight` / `.bias` | [D, D], [D] |
| `encoder.layers.i.norm_conv.weight` | [D] |
| `encoder.layers.i.conv.pointwise_conv1.weight` / `.bias` | [2 D, D, 1], [2 D] |
| `encoder.layers.i.conv.depthwise_conv.weight` / `.bias` | [D, 1, 9], [D] |
| `encoder.layers.i.conv.batch_norm.{weight,bias,running_mean,running_var}` | [D] |
| `encoder.layers.i.conv.pointwise_conv2.weight` / `.bias` | [D, D, 1], [D] |
| `encoder.final_norm.weight` | [D] |
| `transf_decoder._decoder.encoder_bridge.weight` | [1024, D] |
| `transf_decoder._decoder.embedding.token_embedding.weight` (also the output matrix) | [16384, 1024] |
| `transf_decoder._decoder.final_norm.weight` | [1024] |
| `transf_decoder._decoder.layers.i.{self_norm,cross_norm,ffn_norm}.weight` | [1024] |
| `transf_decoder._decoder.layers.i.self_attention.{q,o}_proj.weight` | [1024, 1024] |
| `transf_decoder._decoder.layers.i.self_attention.{k,v}_proj.weight` | [512, 1024] |
| `transf_decoder._decoder.layers.i.cross_attention.{q,k,v,o}_proj.weight` | [1024, 1024] |
| `transf_decoder._decoder.layers.i.{self,cross}_attention.{q,k}_norm.weight` | [128] |
| `transf_decoder._decoder.layers.i.ffn.{gate,up}_proj.weight` | [3072, 1024] |
| `transf_decoder._decoder.layers.i.ffn.down_proj.weight` | [1024, 3072] |
| `aux_ctc.heads.N.net.M.weight` / `.bias` (find them by the start of the name; there is one head) | [14965, D, 1], [14965] |
| `aux_ctc.boundary_head.enc_proj.weight` / `.bias` | [256, D], [256] |
| `aux_ctc.boundary_head.mel_proj.weight` / `.bias` | [256, 128, 5], [256] |
| `aux_ctc.boundary_head.sub` | [8, 256] |
| `aux_ctc.boundary_head.blocks.{0..3}.norm.weight` / `.bias` | [256] |
| `aux_ctc.boundary_head.blocks.{0..3}.conv.weight` / `.bias` | [256, 256, 5], [256] |
| `aux_ctc.boundary_head.blocks.{0..3}.pw.weight` / `.bias` | [256, 256, 1], [256] |
| `aux_ctc.boundary_head.out.weight` / `.bias` | [2, 256, 1], [2] |

The numbers 0, 2, 3, 5, 6 in `pre_encode.conv` are places in a list that also holds the activations.

## Tokens

The decoder starts with six fixed tokens, `13764 7 4 5 221 62`:
`▁` `<|startofcontext|>` `<|startoftranscript|>` `<|pnc|>` `<|verbatim|>` `<|en|>` (punctuation and capitals, verbatim, English).
It ends with `3`, `<|endoftext|>`. There are 255 special tokens; which ones is in `tokenizer.json` under `added_tokens`.

For later: `<|clean|>` is 222 in place of 221, and the last of the six is the language (`<|de|>` is 76; `<|unklang|>`, 21, lets the model find out).

## Constants from the published settings

mel bands 128 · window 400 · step 160 · transform 512 · pre-emphasis 0.97 · dither 1e-5 · longest chunk 35 s · cut within its last 5 s, on windows of 1,600 samples ·
RMS norm: add 2.44140625e-10 · batch norm: add 1e-5 · rotary base 10,000 · word boundary search: window 48, least length 6, penalty 0.05 per 10 ms
