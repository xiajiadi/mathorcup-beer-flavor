# Beer Flavor Lab

[中文主页](../README.md) · [Preliminary paper](../submissions/preliminary/AMCB2603302.pdf) · [Semifinal paper](../submissions/semifinal/AMCB2603302.pdf) · [Release](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/tag/v1.0.0)

What can a laboratory infer about a beer when most chemical measurements are missing? This archive follows team MCB2603302 through both rounds of the 2026 MathorCup Big Data competition, Track A.

The preliminary study pairs 231 chemical fields with 50 sensory targets, examines the stability of chemical rankings and searches for constrained changes to beer profiles. The semifinal uses 225 model inputs and 40 sensory targets. It compares low-alcohol beers with a commercial reference and evaluates predictions under simulated missingness.

## Run both rounds

Use Python 3.12 and a fresh environment. The default CPU models and example inputs are in the repository.

```bash
git clone --depth 1 https://github.com/xiajiadi/mathorcup-beer-flavor.git
cd mathorcup-beer-flavor
uv venv --python 3.12
uv pip install -r semifinal/requirements.txt
uv run --python .venv python scripts/demo.py --verify
```

Each run creates a separate folder under `runs/`. Expect 250 preliminary predictions and three sets of 200 sensory predictions. The verification step recomputes 240 grouped metrics from 200,000 task records and checks 144 measurement masks. Only load serialized models from trusted sources.

## Read the evidence

| Additional random masking | Style macro F1 | Sensory MAE |
| ---: | ---: | ---: |
| 0% | 0.447 | 0.433 |
| 30% | 0.444 | 0.435 |
| 50% | 0.444 | 0.438 |
| 70% | 0.401 | 0.445 |

[Source rows](../semifinal/results/baselines/v3/degradation.csv) use the paired partition and random masking. The 750 held-out predictions per condition cover 250 distinct beers. A second partition reuses those beers. Panel-score thresholds serve as risk proxies. Production defects, new breweries and causal effects of dealcoholization require separate validation.

Start with [sample input](../semifinal/data/examples/full_input.csv), [style and risk predictions](../semifinal/results/inference_examples/predict_v4_default/style_risk.csv), and [sensory intervals](../semifinal/results/inference_examples/predict_v4_default/sensory.csv). See [reproduction notes](reproduce.md) for training and [archive instructions](archive.md) for earlier experiments. The papers and detailed notes are in Chinese.

Original study by [Schreurs et al.](https://doi.org/10.1038/s41467-024-46346-0). Third-party materials retain their respective terms. **Built with PriorLabs-TabPFN** · [Prior Labs license](licenses/TabPFN_model_LICENSE.txt) · [TabICL license](licenses/TabICL_LICENSE.txt)
