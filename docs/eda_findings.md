# Phase 1B EDA findings

## Dataset scope

- Cleaned records: 462,652; Amazon rating-labeled records used for sentiment EDA: 410,646.
- Label eligibility follows the audit: only Amazon rating-derived labels are included.
- Source/category counts:

```
source   category                
amazon   Beauty_and_Personal_Care    138334
         Home_and_Kitchen            136230
         Electronics                 136082
twitter  customer_support             44656
semeval  Laptops                       3676
         Restaurants                   3674
```

## Label balance by category and split

```
label                             neg    neu    pos
category                 split                     
Beauty_and_Personal_Care test    1458   1247  11049
                         train  11865  10235  88767
                         val     1448   1271  10994
Electronics              test    1814   1031  11083
                         train  14218   8139  86187
                         val     1827   1015  10768
Home_and_Kitchen         test    1412    995  11087
                         train  11104   8032  89945
                         val     1378   1003  11274
```

## Text lengths

- Character length by label:
```
          count    mean     std  min    25%    50%    75%     max
label                                                            
neg     46524.0  319.30  363.60  9.0   95.0  196.0  396.0  3096.0
neu     32968.0  401.89  427.59  7.0  118.0  256.0  527.0  3298.0
pos    331154.0  328.63  377.91  6.0   87.0  201.0  419.0  3564.0
```
- Token length by label:
```
          count   mean    std  min   25%   50%    75%    max
label                                                       
neg     46524.0  60.24  67.94  3.0  18.0  37.0   75.0  512.0
neu     32968.0  76.31  80.00  3.0  23.0  49.0  101.0  512.0
pos    331154.0  61.97  70.76  3.0  16.0  38.0   80.0  512.0
```

## Discriminative n-grams

Informative Dirichlet log-odds (z-score), not raw frequency:

| Label | Top terms |
|---|---|
| neg | return, waste, money, disappointed, returned, waste money, returning, cheap, poor, stopped, broke, useless, work, months, tried |
| neu | ok, okay, unfortunately, didn, stars, just ok, maybe, disappointed, average, difficult, better, isn, did, bad, does |
| pos | great, love, easy, perfect, nice, works, happy, highly, perfectly, works great, easy use, excellent, soft, sturdy, skin |

## Label-noise proxy

Among 331,154 Amazon reviews rated 4 or 5, 56,825
(17.16%) contain at least one of the 15 strongest
negative-class log-odds terms. This is a keyword review-prioritization proxy, not a
human-verified disagreement rate.

## Duplicates and short text

- Exact normalized-text duplicates (case and whitespace normalized): 0.23% of cleaned rows.
- Near-duplicate estimate: 0/500 seeded sample rows have a nearest
  character 4-5-gram TF-IDF neighbor at cosine similarity >= 0.95;
  estimated sample share 0.00%.
- Empty-ish text (three or fewer whitespace tokens): 6,324/462,652 (1.37%).

## Figures

See docs/figures/class_balance_category_split.png, text_length_by_class.png,
discriminative_log_odds.png, rating_distribution_over_time.png, and category_skew.png.
