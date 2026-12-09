# decision-model-canary

Black-box checks for hosted "decision models": APIs that take a block of text plus typed questions (yes/no, pick one, score) and return probabilities instead of prose.

Two questions, four models, same inputs for all of them.

1. **Does the model read the whole input?** A canary test.
2. **Are the probabilities right?** A test where the correct probability is known exactly.

Models tested on Dec 9, 2026:

| Model | Vendor | Endpoint |
|---|---|---|
| `gpt-6-luna` | OpenAI | `POST https://api.openai.com/v1/decisions` |
| `jev-1.14.0` | TypeSafe | `POST https://api.typesafe.ai/v1/systemone` |
| `clef` | Cloudflare Workers AI | `POST .../ai/run/@cf/cloudflare/clef` |
| `clef-flash` | Cloudflare Workers AI | `POST .../ai/run/@cf/cloudflare/clef-flash` |

## Results

### Canary: all four read the whole input

One known sentence is hidden in fact-free filler text at the start, the middle, or the end, with a no-fact control. The model is asked a yes/no question about it, plus a decoy question about a fact that never appears.

![How the canary test works](figures/canary_method.png)

| Model | Largest input read with fact at end (tokens) | Fact present, lowest answer | Fact absent, highest answer | Past the limit |
|---|---|---|---|---|
| `gpt-6-luna` | 917,063 | 1.00 | 0.00 | HTTP 400 |
| `jev-1.14.0` | 253,036 (long-context header) | 0.98 | 0.01 | HTTP 400 |
| `clef` | 58,026 | 0.98 | 0.02 | HTTP 422 |
| `clef-flash` | 37,202 | 0.98 | 0.02 | HTTP 413 |

No model silently dropped part of the input. Every model returned an explicit error past its limit. `jev-1.14.0` read 28,466 tokens without its long-context header and returned HTTP 400 above that.

Two oddities:

- `clef-flash` lists a 24,576-token window but accepted and correctly read 37,202 tokens.
- On `clef`, questions in the same request interact slightly. The canary answer was 0.995 asked alone, 0.991 asked first, and 0.976 to 0.980 asked second. `gpt-6-luna` and `jev-1.14.0` showed no change.

### Bags: the question form you can trust depends on the model

Each of 100 bags states its token counts, for example "12 red, 5 green, 2 blue, 1 yellow tokens (20 in total)", so the probability of each colour is known exactly. The same event is asked three ways: a yes/no question per colour, one four-way choice, and a two-way choice per colour ("is red" against "is a colour other than red"). The design follows [Typed Decision Probabilities Can Fail Silently](https://arxiv.org/abs/2611.40528).

`gpt-6-luna` refused the four-way choice on 6 bags. All numbers below are on the 94 bags that every model answered in full.

![Wrong decisions by model and question form](figures/bag_wrong_decisions.png)

Wrong threshold decisions, with mean absolute error in brackets. Always answering 25% scores 14.4% (0.150).

| | `gpt-6-luna` | `jev-1.14.0` | `clef` | `clef-flash` |
|---|---|---|---|---|
| Yes/no question | 0.5% (0.003) | 3.4% (0.032) | 11.6% (0.121) | 12.0% (0.116) |
| Four-way choice | 17.2% (0.156) | 4.9% (0.043) | 21.2% (0.208) | 15.8% (0.149) |
| Two-way choice | 9.1% (0.084) | 11.8% (0.107) | 12.8% (0.120) | 12.5% (0.125) |
| Top pick correct (of 94) | 74 | 94 | 93 | 89 |
| Mean top probability (truth 0.50) | 0.73 | 0.46 | 0.91 | 0.79 |
| First-listed option (truth 0.26) | 0.45 | 0.26 | 0.30 | 0.28 |
| Last-listed option (truth 0.27) | 0.11 | 0.27 | 0.29 | 0.27 |

A decision is wrong when the answer and the true probability fall on opposite sides of a threshold, pooled over 0.1, 0.3, 0.5, 0.7 and 0.9.

What stands out:

- `gpt-6-luna` yes/no answers are close to exact. Its four-way choice is no better than always answering 25%, picks a colour that is not the most likely one in 20 of 94 bags, and favours the first-listed option.
- `jev-1.14.0` is the only model whose four-way choice is accurate. Its two-way choice is its weak form: the four "is this colour" answers sum to 0.59 on average instead of 1.
- `clef` picks the right colour 93 times in 94 but puts 0.91 on it when the truth averages 0.50. That overconfidence makes its four-way choice worse than always answering 25%.
- Every four-way choice sums to exactly 1 on every model. A distribution that sums to 1 says nothing about whether it is right.

## Limits of this work

- One run, one seed, one day. Hosted models change under the same name.
- The canary is an easy test. It shows the input is read. It does not show how well a model reasons over long text.
- In the bag test the choice list follows the order the colours appear in the text, so the first-option bias on `gpt-6-luna` cannot yet be separated into list order and text order.
- Only string input, yes/no and choice questions were tested. No images, no structured input, no score questions.
- `gpt-6-luna` and `jev-1.14.0` return probabilities rounded to two decimals.

## Run it

Python 3, standard library only. `charts.py` also needs `matplotlib`.

```bash
# OpenAI
export OPENAI_API_KEY=...
python3 canary.py smoke
python3 canary.py sweep            # fact at start / middle / end / absent, per size
python3 canary.py depth --size 128000
python3 canary.py order --size 16000
python3 canary.py repeat --size 16000
python3 bags.py run && python3 bags.py report

# TypeSafe Jev (JEV_LONG=1 adds the long-context header)
export TYPESAFE_API_KEY=...
python3 jev.py smoke
python3 jev.py canary sweep --sizes 500,2000,8000,24000,32000
JEV_LONG=1 python3 jev.py canary sweep --sizes 32000,64000,128000,215000,240000
python3 jev.py bags run && python3 jev.py bags report

# Cloudflare Clef (CLEF_MODEL=clef or clef-flash)
export CLOUDFLARE_API_TOKEN=... CLOUDFLARE_ACCOUNT_ID=...
python3 clef.py canary sweep --sizes 500,2000,8000,32000,50000,64000
python3 clef.py bags run && python3 clef.py bags report

# Four-model summary and figures, from the logs, no network
python3 compare.py
python3 charts.py
```

Large sweeps send a lot of input tokens. The Cloudflare free tier (10,000 neurons a day) is not enough for the full Clef run.

## Files

| File | What it is |
|---|---|
| `canary.py` | Canary test and the OpenAI client |
| `bags.py` | Bag test and its scoring |
| `jev.py` | Translates the same requests to TypeSafe Jev and the answers back |
| `clef.py` | Points `jev.py` at Cloudflare Clef, which uses the same request shape |
| `compare.py` | Four-model summary on the common bags, written to `summary.json` |
| `charts.py` | Draws `figures/` from `summary.json` |
| `responses.jsonl`, `bags.jsonl` | Logged `gpt-6-luna` responses |
| `jev_responses.jsonl`, `jev_bags.jsonl` | Logged `jev-1.14.0` responses |
| `clef_*.jsonl`, `clef-flash_*.jsonl` | Logged Clef responses |

Logs hold the questions, the response, and a hash of the request body. They never hold a key.
