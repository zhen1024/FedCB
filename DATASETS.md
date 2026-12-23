# Dataset sources and expected files

The experiments use three public benchmark datasets. Their original licenses
remain in force and are not replaced by any license applied to the code.

## ML-100K

Official source: https://grouplens.org/datasets/movielens/100k/

Expected interaction file: `data/100k/ratings.dat`

Each line contains four comma-separated fields:

```text
user_id,item_id,rating,timestamp
```

The semantic file `item_genre.pt` stores `multi_hot`, `primary`,
`genre_names`, and `missing`. The graph file `item_graphs.pt` stores the
normalized collaborative and semantic item graphs used by SemGCL.

## ML-1M

Official source: https://grouplens.org/datasets/movielens/1m/

Expected interaction file: `data/ml-1m/ratings.dat`

Each line contains four fields separated by `::`:

```text
user_id::item_id::rating::timestamp
```

The semantic and graph files use the same structures as ML-100K.

## LastFM-2K

Official source: https://grouplens.org/datasets/hetrec-2011/

Expected interaction file: `data/lastfm-2k/ratings.dat`

Each line contains four comma-separated fields:

```text
user_id,artist_id,implicit_feedback,preprocessing_order
```

The semantic file `item_genre.pt` stores the super-genre labels derived from
the public tag information.

## Redistribution note

The MovieLens license states that the datasets may not be redistributed
without separate permission. For that reason, this public code archive keeps
only the required directory structure and points users to the official
download pages.
