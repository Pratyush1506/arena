# ETA Challenge — Full Journey Log

## The Starting Point

### What we were given
A starter repo with a baseline XGBoost model that predicts NYC taxi trip duration in seconds.

**Input at inference time:**
```
pickup_zone      → NYC taxi zone ID (1-265)
dropoff_zone     → NYC taxi zone ID (1-265)
requested_at     → ISO 8601 datetime string
passenger_count  → number of passengers
```
**Output:** predicted `duration_seconds` (float)

**Data available:**
- `train.parquet` — 36.7M trips from Jan–mid Dec 2023 — used for training only
- `dev.parquet` — 1.2M trips from last 2 weeks of Dec 2023 — used for local validation
- `sample_1M.parquet` — 1M row sample covering full year Jan–Dec 2023 — used for EDA only
- `eval set` — 50k trips from a held-out 2024 holiday slice (held by Gobblecube, never distributed)

**Scoring metric:** Mean Absolute Error (MAE) in seconds. Lower is better.

**grade.py vs train.py:**
- `train.py` — builds the model, prints MAE by calling model.predict() in batch
- `grade.py` — the real validation, calls predict() one request at a time exactly like the grader will. Always run grade.py for the official local score before submitting.

---

### The baseline model (what we started with)

File: `baseline.py`

**Features used (6 total):**
- `pickup_zone` — raw zone ID
- `dropoff_zone` — raw zone ID
- `hour` — hour of day (0-23)
- `dow` — day of week (0=Monday, 6=Sunday)
- `month` — month of year (1-12)
- `passenger_count` — number of passengers

**Model:** XGBoost with MSE objective, 400 trees, max depth 8

**Baseline score:**
- train.py MAE: ~354s
- grade.py MAE: ~354s

**Key problem with the baseline (noted in README):**
A dead-simple 10-line zone-pair lookup table (no ML) scores ~300s — better than the XGBoost baseline. This means the baseline isn't using geography well at all.

---

## Part 1 — Exploratory Data Analysis (EDA)

All EDA was done on `dev.parquet` (1.2M rows) except monthly analysis which required `sample_1M.parquet` because dev.parquet only covers December.

---

### Step 1 — Dataset basics

**What we checked:** Shape, column types, null values, basic stats via `df.describe()`

**What we found:**
- 1,230,911 rows, 5 columns
- No null values in any column
- `duration_seconds`: mean ~998s, but max 10,756s — very wide range
- `pickup_zone` / `dropoff_zone`: range 1-265, clean
- `passenger_count`: min is 0 — suspicious

---

### Step 2 — Duration distribution

**What we did:** Plotted a histogram of `duration_seconds` with 100 bins.

**What we saw:**
- Peak at 400–600 seconds (~7-10 minutes) — where most trips live
- Sharp drop-off after 2,000 seconds (~33 minutes)
- Long tail all the way to 10,756 seconds (~3 hours) — very few but they exist
- Heavily right-skewed distribution

**What this means:**
- The global mean (~998s) is pulled up by the long tail
- Predicting the mean gives ~580s MAE — terrible because most trips are shorter
- Extreme outlier trips will disproportionately hurt the model during training

**What we did about it:**
- Clipped `y_train` at 3,600 seconds (1 hour) — the model stops wasting capacity on rare 3-hour trips
- Chose clip over log transform because log transform amplifies errors when reversed with `exp()`, directly hurting MAE
- Result: **289s → confirmed improvement**

---

### Step 3 — Passenger count

**What we did:** Ran `value_counts()` on `passenger_count`.

**What we saw:**
```
0     14,860    ← impossible — real trips must have ≥1 passenger
1    891,642    ← 72% of all trips
2    194,234
3     61,082
4     45,787
5     14,450
6      8,845
7          3    ← NYC taxis max out at 4-5 legally
8          5
9          3
```

**What this means:**
- 14,860 trips with 0 passengers are garbage data
- 72% of trips have exactly 1 passenger — feature is too skewed to be useful
- `passenger_count` is mostly noise for predicting duration

**What we did about it:** Dropped `passenger_count` entirely from the feature set.

---

### Step 4 — Hour of day pattern

**What we did:** Extracted hour from `requested_at`, grouped by hour, plotted average duration.

**What we saw:**
- **3am = shortest (~700s)** — empty roads, fast trips
- **5am spike (~990s)** — early airport runs, longer distance trips
- **Dip at 8-9am (~900s)** — morning commute but short office trips
- **Peak at 4-5pm (~1150-1180s)** — evening rush hour, worst traffic of the day
- **Drops after 6pm** as traffic clears
- Nearly **500 second range** between best and worst hours

**What we did about it:**
- Added `is_rush_hour` — 1 if weekday between 3pm–7pm
- Added `is_late_night` — 1 if between 1am–4am

---

### Step 5 — Day of week pattern

**What we did:** Extracted day of week, grouped and plotted average duration.

**What we saw:**
- **Sunday = shortest (~830s)** — less traffic, shorter trips
- **Thursday = longest (~1080s)** — peak of work week
- ~250 second difference between best and worst days

**What we did about it:** Kept `dow` as-is from the baseline.

---

### Step 6 — Zone pair patterns

**What we did:** Computed average duration per (pickup_zone, dropoff_zone) pair.

**Longest trips:** Almost all involve Zone 132 = JFK Airport (3,600–4,200s)
**Shortest trips:** Almost all same pickup and dropoff zone (150–265s)

**What we did about it:**
- Added `zone_pair_avg` — historical average duration per (pickup, dropoff) pair
- Added `is_same_zone` — binary flag, 1 if pickup == dropoff zone

---

### Step 7 — Geographic distance vs duration

**What we did:** Downloaded NYC taxi zone shapefile, computed zone centroids (lat/lon), plotted average duration by distance bucket.

**What we saw:**
- Nearly linear relationship from 0–15km
- 0km → ~420s, 5km → ~1300s, 15km → ~2300s
- Clear upward trend confirming distance is a strong signal

**What we did about it:**
- Added `pickup_lat`, `pickup_lon`, `dropoff_lat`, `dropoff_lon`
- Added `haversine_distance` — straight-line distance between zone centroids in km

**Important:** Used geopandas locally to compute centroids once → saved to `data/zone_centroids.csv`. geopandas is NOT in requirements.txt to avoid Docker build issues.

---

### Step 8 — Distance × rush hour interaction

**What we did:** Compared trip duration during rush vs non-rush across distance categories.

**What we saw:**
- Rush hour adds time across ALL distance categories
- Very long trips (10km+): ~1,100s extra during rush hour
- Gap grows with distance

**What we tried:** Added `distance_x_rush = haversine_distance × is_rush_hour`
**Result:** No improvement — `zone_pair_avg` already encodes this implicitly. Reverted.

---

### Step 9 — Monthly patterns

**What we did:** Used `sample_1M.parquet` to plot average duration by month.
Note: dev.parquet only has December data — cannot do monthly EDA on it.

**What we saw:**
- January shortest (~877s), September peak (~1080s), December high (~1068s)
- ~200 second range across months

**What we did about it:** Nothing — `month` feature already in model covers this.

---

### Step 10 — Weekend vs weekday

**What we did:** Compared average duration for weekday vs weekend trips.

**What we saw:**
- Weekday ~1012s vs Weekend ~935s — ~77 second gap
- Clear signal confirmed

**What we tried:** Added `is_weekend` binary flag
**Result on 15% data:** No improvement (286.2s vs 286.1s)
**Result on full data:** No improvement — `dow` already captures this completely
**Decision:** Kept in feature set regardless — zero cost, EDA confirmed real signal

---

### Step 11 — Zone-level averages

**What we did:** Plotted average duration per pickup zone (sorted).

**What we saw:**
- Smooth ramp from ~150s to ~4,400s across 263 zones
- Nearly 4,000 second range — very strong signal
- Some zones are consistently slow/fast regardless of destination

**What we tried:** Added `pickup_zone_avg` and `dropoff_zone_avg`
**Result on 15% data:** 285.8s (small improvement from 286.1s)
**Result on full data:** 286.2s — no improvement
**Why:** On full data, `zone_pair_avg` with 44,697 pairs already encodes zone-level patterns implicitly

---

### Step 12 — Zone pair trip count

**What we did:** Plotted distribution of trip count per zone pair.

**What we saw (on sample_1M):**
- 6,206 pairs have only 1 trip (37% of all pairs)
- 10,176 pairs have fewer than 5 trips (61% of all pairs)
- Most pairs are very rare — unreliable averages

**What we tried:** Added `zone_pair_count` — how many trips backed each pair's average
**Result on 15% data:** 286.1s — slightly worse than without it (285.8s)
**Result on full data:** 286.2s — no improvement
**Why:** XGBoost already handles unreliable averages implicitly through the tree structure

---

### Step 13 — Fallback for unseen zone pairs

**The problem:** Zone pairs not seen in training get a bad fallback.
- 15% data: 29,589 pairs known
- Full data: 44,697 pairs known
- Total possible: ~70,225 pairs

**What we tried:**

Option A — Global mean fallback (~998s): ignores distance completely. Bad.

Option B — Linear fallback: fit `duration = intercept + slope × distance_km` from training pairs.
Full data: `duration = 871.4 + 114.5 × distance_km`
**Result: 286.1s on 15% data — best fallback approach**

Option C — NaN (let XGBoost decide):
**Result: 287.2s on 15% data — slightly worse**

**What we kept:** Linear fallback (Option B)

---

## Part 2 — Full Feature Set (Final)

### Feature comparison

| Feature | Baseline | Our model | Reason |
|---|---|---|---|
| `pickup_zone` | ✅ | ✅ | Kept |
| `dropoff_zone` | ✅ | ✅ | Kept |
| `hour` | ✅ | ✅ | Kept |
| `dow` | ✅ | ✅ | Kept |
| `month` | ✅ | ✅ | Kept |
| `passenger_count` | ✅ | ❌ | Dropped — mostly noise |
| `zone_pair_avg` | ❌ | ✅ | Strongest signal — historical avg per zone pair |
| `is_same_zone` | ❌ | ✅ | Same-zone trips are a distinct category |
| `is_rush_hour` | ❌ | ✅ | Weekday 3-7pm peak from EDA |
| `is_late_night` | ❌ | ✅ | 1-4am minimum from EDA |
| `pickup_lat/lon` | ❌ | ✅ | Zone centroid coordinates |
| `dropoff_lat/lon` | ❌ | ✅ | Zone centroid coordinates |
| `haversine_distance` | ❌ | ✅ | Distance between zone centroids |
| `is_weekend` | ❌ | ✅ | EDA confirmed 77s gap — kept despite no score improvement |
| `pickup_zone_avg` | ❌ | ✅ | Zone-level average — helps for unseen pairs |
| `dropoff_zone_avg` | ❌ | ✅ | Zone-level average — helps for unseen pairs |
| `zone_pair_count` | ❌ | ✅ | Trust signal for zone pair averages |

**Total: 17 features (vs 6 in baseline)**

---

### Feature importances (from trained model on 15% data)

| Feature | Importance |
|---|---|
| `zone_pair_avg` | **63.6%** |
| `haversine_distance` | **23%** |
| `is_rush_hour` | 4% |
| `hour` | 2.8% |
| `dow` | 1.3% |
| `is_late_night` | 1.3% |
| `month` | 0.9% |
| `pickup/dropoff lat/lon` | ~0.5% each |
| Everything else | <0.5% each |

**Key insight:** `zone_pair_avg` dominates at 63.6%. Most features we added on top of it didn't help on full data because it already encodes their patterns implicitly.

---

### How zone_pair_avg works

**At training time:**
```python
lookup = df.groupby(["pickup_zone", "dropoff_zone"])["duration_seconds"].mean().to_dict()
# Full data: 44,697 unique pairs
# Example: {(132, 230): 3968.0, (145, 145): 147.5, ...}
```

**Fallback for unseen pairs:**
```python
slope, intercept = np.polyfit(distances, durations, 1)
# Full data: duration = 871.4 + 114.5 × distance_km
zone_pair_avg = 871.4 + 114.5 × haversine_distance
```

**Saved in model.pkl:**
```python
{
    "model": xgb_model,
    "zone_pair_lookup": lookup,
    "centroids": centroids,
    "fallback_slope": 114.5,
    "fallback_intercept": 871.4,
    "pickup_zone_avg": dict,
    "dropoff_zone_avg": dict,
    "pair_count": dict,
}
```

---

### Things we tried that didn't work

| Experiment | 15% MAE | Full MAE | Why it failed |
|---|---|---|---|
| Manhattan distance | No change | — | zone_pair_avg already encodes distance |
| `distance × rush_hour` feature | No change | — | zone_pair_avg already encodes rush hour |
| NaN fallback for unseen pairs | 287.2s | — | Too few unseen pairs for XGBoost to learn |
| `reg:absoluteerror` objective | Timed out | — | XGBoost MAE objective is very slow |
| `is_weekend` flag | 286.2s | 286.2s | `dow` already captures weekend pattern |
| `pickup_zone_avg` + `dropoff_zone_avg` | 285.8s | 286.2s | zone_pair_avg supersedes on full data |
| `zone_pair_count` | 286.1s | 286.2s | XGBoost handles unreliable averages implicitly |

---

## Part 3 — Complete Results Progression

| Version | Change | Data | train.py MAE | grade.py MAE |
|---|---|---|---|---|
| Baseline | 6 features, original | Full | 354s | 354s |
| Zone-pair lookup only (no ML) | Simple average table | — | — | ~300s |
| v1 | + zone_pair_avg, is_same_zone, is_rush_hour, is_late_night, drop passenger_count | 15% | 294s | — |
| v1 grade | Same | Full | — | 293s |
| v2 | + clip y_train at 3600s | 15% | 289s | — |
| v3 | + haversine, lat/lon | 15% | 286.5s | — |
| v4 | + linear fallback for unseen pairs | 15% | 286.1s | — |
| v5 | Full data training | Full | 284.3s | 286s |
| v6 | + is_weekend, pickup/dropoff zone avg, zone_pair_count | 15% | 285.8s | — |
| **v6 full** | Same on full data | **Full** | **284.3s** | **286.2s** |

**Total improvement: 354s → 286s. ~68 seconds, ~19% reduction over baseline.**

---

## Part 4 — Infrastructure Decisions

### Sampling for fast experiments
- `python train.py` → 15% data (~5.5M rows), ~1 minute
- `FULL=1 python train.py` → full 36.7M rows, ~28 minutes

Key insight: 15% sample MAE (~286s) closely tracks full data MAE (~284s). The model is feature-limited, not data-limited.

### model.pkl format
Stores a dictionary with model + all lookup tables needed at inference time. predict.py handles both old (bare model) and new (dict) formats for backward compatibility.

---

## Part 5 — What's Next

### Worth trying
1. **LightGBM swap** — faster training, sometimes better accuracy. Easy drop-in replacement for XGBoost.
2. **More trees** — increase n_estimators from 400 to 800. Longer training but might help.
3. **`is_holiday` for specific dates** — Dec 25, Jan 1, Thanksgiving. Eval set is a holiday slice.
4. **Zone-pair median instead of mean** — more robust to outlier trips within a pair.

### Not worth pursuing (already tried)
- Manhattan distance — no improvement
- `distance × rush_hour` interaction — no improvement
- NaN fallback — slightly worse than linear fallback
- `reg:absoluteerror` objective — too slow
- `is_weekend` — dow already covers it
- Zone-level averages — zone_pair_avg supersedes on full data
- `zone_pair_count` — XGBoost handles implicitly
- Log transform — more complex than clip, similar benefit
- Deep learning / zone embeddings — requires GPU
