# Phase 1B EDA findings

## Dataset scope

- Cleaned records: 462,652.
- Amazon rating-labeled records used for sentiment EDA: 410,646.
- Label eligibility follows the audit: only Amazon rating-derived labels are included.
- Source/category counts:

```
                                    rows
source  category
amazon  Beauty_and_Personal_Care  138334
        Home_and_Kitchen          136230
        Electronics               136082
twitter customer_support           44656
semeval Laptops                     3676
        Restaurants                 3674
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

Among 331,154 Amazon reviews rated 4 or higher,
85,620
(25.86%) contain at least one of the 25 strongest
negative-class log-odds terms. This is a keyword review-prioritization proxy, not a
human-verified disagreement rate.

## Duplicates and short text

- Exact normalized-text duplicates (case/whitespace normalized): 0.23%.
- Near-duplicate estimate: 0/500 seeded sample rows have a nearest
  character 4-5-gram TF-IDF neighbor at cosine similarity >=
  0.95;
  estimated sample share 0.00%.
- Empty-ish text (3 or fewer tokens): 6,324/462,652
  (1.37%).

## Rating distribution over time

```
rating   1.0   2.0   3.0    4.0    5.0
year
1999       0     1     0      0      0
2000       0     0     2      4     16
2001       1     2     1      3     20
2002       4     3     2      5     26
2003       5     2     3     12     22
2004      15     8     8     26     69
2005      14     4    14     28    110
2006      27     7    22     32    155
2007      38    27    41     97    277
2008      55    38    53    135    378
2009      68    53    69    141    432
2010     136    75   128    292    688
2011     211   154   236    515   1498
2012     314   210   386    823   2528
2013     568   458   875   1783   5560
2014     919   668  1210   2540   8430
2015    1309  1016  1788   3507  13453
2016    1654  1151  2207   4381  16923
2017    2034  1431  2501   5127  18307
2018    2492  1678  2895   5919  22102
2019    3401  2155  4022   8500  34884
2020    4303  2688  4891  10861  42812
2021    5010  2992  5191  10554  43778
2022    4661  2955  5225  10750  40874
2023     945   564  1198   2585   9192
```

## Figures

See docs/figures/class_balance_category_split.png, text_length_by_class.png,
discriminative_log_odds.png, rating_distribution_over_time.png, and category_skew.png.
