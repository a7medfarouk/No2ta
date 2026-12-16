# Data preparation: cleaning, splitting and cutting

Study notes for the discussion. All examples are **made up** (no dataset text). Counts are for the training set, from `data/processed/split_report.json`, unless a line says otherwise.

The order is: **read → split by document → clean → cut into pieces → apply the special-case rules → filter**.

## 0. Reading the raw file

The file is 3.25 GB (542,947 documents), so it is read in chunks of 20,000 rows and each chunk is released before the next one. In the EDA we kept only small numbers per row (length, line count, a hash), plus the full text of a 5% sample (every 20th row) for the checks that need text.

**Why:** holding all the text would need roughly 8-10 GB of RAM, and chunking would then gain nothing.

## 1. Splitting into train, dev and internal test

Code: `src/no2ta/split.py`. The split is **by document**, so no document is in two sets.

1. Skip empty documents (12).
2. Mark duplicates by the Franco text, ignoring spacing and letter case (15). The first copy is kept.
3. Shuffle with a fixed seed (42).
4. First 2,000 documents → **dev**, next 2,000 → **internal test**, the rest → **train**.

| Set | Documents | Used for | Pieces |
|---|---|---|---|
| Train | 538,920 | training | 9,312,856 |
| Dev | 2,000 (answer key: 1,713) | choosing models and settings | 35,279 (loss checks) |
| Internal test | 2,000 (answer key: 1,698) | a held-out score | 34,827 (loss checks) |
| devmini | the first 200 of the dev key | watching training | 3,879 |

The training pieces go into **5 random slices of about 1.86M each**. One slice was one "epoch", so 5 epochs = one pass over the data. `train_100k` (92,796 pieces) is a subset of slice 1, used for the small comparisons.

## 2. Cleaning (normalization)

Code: `src/no2ta/normalize.py`. **Rule: only remove or unify what the model could never guess from the Franco.** Everything else stays, because CER compares characters exactly.

### What we change (both sides)

`·` means a space.

| Change | Before → after | Why |
|---|---|---|
| Windows/Mac line endings → `\n` | `\r\n` → `\n` | one kind of line break |
| Remove invisible characters (direction marks, zero-width spaces, BOM) | you can't see them | impossible to predict |
| Remove control characters; tab → space | | junk |
| Old "shaped" Arabic letters → the normal letter | `ﻌ` (U+FECC) → `ع` (U+0639); `ﻻ` → `لا` | same letter, different code |
| Remove tatweel | `كـــده` → `كده` | pure stretching |
| Remove emojis | `tamam 👍` → `tamam` | the TAs said the hidden test has none |
| Unusual or repeated spaces → one space | `ana····rawa7t` → `ana·rawa7t` | spaces count in CER |
| No spaces at the start or end of a line | `··ana·rawa7t···` → `ana·rawa7t` | invisible, typed by accident |

**About the shaped letters:** the computer compares codes, not shapes. An old code would be treated as a different character (and could become `<unk>`). The normal `ع` still displays connected inside a word such as تعور, because the screen picks the shape from the position.

### What we never change

| Kept | Why |
|---|---|
| Franco capital letters | English words are copied into the Arabic with their capitals (we had planned to lowercase; the EDA reversed this) |
| Franco digits | `2`, `3`, `5`, `7` are often letters: `3arabi` → عربي |
| Arabic spelling: أ إ آ ا, ة, ى, tashkeel like `جداً` | merging them would create errors against the reference |
| Punctuation and blank lines | they are part of the answer |

Cleaning runs on both sides of the training data and on the Franco input at prediction. Removing tatweel costs about 0.01 CER points where the reference keeps it.

## 3. Cutting documents into training pieces

Code: `cut_training_pair()` in `src/no2ta/pieces.py`. The median document is about 2,000 characters, too long for the model, so it is cut into short Franco/Arabic pairs.

### Step 1: the line counts must match

If the two sides have a different number of non-blank lines, the **whole document is skipped**, because we pair line 1 with line 1, line 2 with line 2, and so on.

| Set | Skipped documents |
|---|---|
| Train | 62,212 of 538,920 (**11.5%**) |
| Dev | 233 of 2,000 |
| Internal test | 234 of 2,000 |

Example: the Arabic broke line 2 into two lines.

| Line | Franco (3 lines) | Arabic (4 lines) |
|---|---|---|
| 1 | ezayak ya ahmed | ازيك يا أحمد |
| 2 | ana kont fel gam3a w ba3den rawa7t | أنا كنت في الجامعة |
| 3 | hanet2abel bokra? | وبعدين روحت |
| 4 | | هنتقابل بكرة؟ |

### Step 2: drop the last line of long documents that look cut off

Condition (**both**): the Franco is over **4,000 characters** and its **last character** is not one of `. ! ? ؟ … : " ) »`. Then the last line pair is dropped from **both** sides. Done for **12,964** training documents.

| Line | Franco | Arabic |
|---|---|---|
| last | ana kont fel gam3a w ba3den | أنا كنت في الجامعة وبعدين روحت البيت ونمت. |

The line counts match, but the Arabic has words the Franco never wrote.

Why 4,000 (EDA notebook, section 5b, 5% sample), share of documents that end properly:

| Franco length | Franco | Arabic |
|---|---|---|
| up to 1,000 | 78% | 77% |
| 1,000-2,000 | 87% | 87% |
| 2,000-3,000 | 86% | 86% |
| 3,000-4,000 | 77% | 79% |
| 4,000-4,500 | **45%** | 78% |
| 4,500-5,000 | **22%** | 78% |
| 5,000-7,000 | 20% | 77% |

Some documents just don't end with punctuation (about 1 in 5, on both sides). Above 4,000 **only the Franco** changes, so the Franco was cut off. This is strong evidence, not proof for each document.

### Step 3: split lines into sentences

A sentence ends at `. ! ? ؟ …` **followed by a space**. A line is split only if **both sides have the same number of sentences**; otherwise the whole line is one piece.

| Franco | Arabic | Result |
|---|---|---|
| ana rawa7t. w nemt. | أنا روحت. ونمت. | 2 and 2 → **two pieces** |
| ana rawa7t. w nemt 3ala tool | أنا روحت، ونمت على طول | 2 and 1 → **kept whole** |
| el nos5a 3.5 gamda | النسخة ٣.٥ جامدة | no space after the dot → not split |

Keeping the line whole creates **no mismatch**: both sides still say the same thing. Commas (`,` `،`) do not end a sentence.

2,557,212 lines were split into sentences; 41,590 were kept whole because the counts differed.

### Step 4: special-case rules

See section 4.

### Step 5: filter the pieces

| Dropped when | Pieces | Share |
|---|---|---|
| either side is over **384 characters** | 28,366 | 0.28% |
| Arabic length ÷ Franco length is outside **0.5-1.5** | 7,677 | 0.08% |

The median ratio is 0.83 (short vowels are not written in Arabic), so a pair far from it is probably broken:

| Franco | Arabic | Result |
|---|---|---|
| tamam | تمام يا فندم هبعتلك التقرير بكرة | ratio far above 1.5 → dropped |

In training, a long piece is **dropped, not cut**: cutting would mean guessing where the matching point is in the Arabic.

## 4. Special-case rules (TA notes of 6 December)

Code: `src/no2ta/special.py`. The hidden test has Arabic-Indic digits, no emojis, no Arabic in the Franco and no English in the Arabic. Shares are out of about 10 million pieces, before any drops.

### Dropped pieces

| Case | Franco | Arabic | Pieces | Share |
|---|---|---|---|---|
| Arabic letters in the Franco | ana 3ayez أروح el gam3a | أنا عايز أروح الجامعة | 549,748 | 5.5% |
| Nothing left after the fixes | OK | OK | 34,933 | 0.35% |
| A Franco number, but no digits in the Arabic | 3andi 2 ketab | عندي كتابين | 29,187 | 0.29% |
| English word in the Arabic that isn't in the Franco | ab3atly el malaf | ابعتلي file | 16,599 | 0.17% |
| Franco is plain English (2+ common English words) | the meeting was moved | الاجتماع اتأجل | 9,165 | 0.09% |
| List marker on one side only (`1.` `2)` `a.` at the start) | 2) hanet2abel bokra | هنتقابل بكرة | 7,063 | 0.07% |
| Another script (Hebrew, Hindi, Chinese...) | ya3ni 你好 | يعني 你好 | 5,377 | 0.05% |
| Fully vocalized Arabic (marks on more than 25% of letters) | bism allah | بِسْمِ اللَّهِ | 3,832 | 0.04% |
| HTML tags | `<br> ezayak` | `<br> ازيك` | 2,277 | 0.02% |
| **Total** | | | **658,181** | **6.6%** |

A list marker on **both** sides (`2) ...` and `٢) ...`) is kept.

### Fixed pieces

| Fix | Before (Franco / Arabic) | After (Franco / Arabic) | Pieces | Share |
|---|---|---|---|---|
| Digits in the **Arabic** → `٠-٩` | 3andi 2 ketab / عندي 2 كتاب | 3andi 2 ketab / عندي ٢ كتاب | 1,149,389 | 11.5% |
| English words on both sides removed from both | hanebda2 el meeting bokra / هنبدأ ال meeting بكرة | hanebda2 el bokra / هنبدأ ال بكرة | 451,041 | 4.5% |

The Franco keeps its Western digits. The model learns when `2` is a number (→ `٢`) and when it is a letter (`so2al` → سؤال).

### Why Arabic words are dropped in training, not removed

English words are copied exactly, so finding them on the other side is reliable. Arabic words may be spelled differently on the two sides, or be a whole phrase. With plenty of data, dropping was the simple, safe choice. We did not test removing them.

(In the **answer keys** we do remove them from both sides, because a key is a whole document and we can't drop part of it: see section 6.)

### Punctuation is not a training rule

`% , ; ?` → `٪ ، ؛ ؟` is applied to the **answer keys** and to **every prediction**. The training pieces keep the data's own mix.

The model learns the writers' usual habits for other punctuation. All punctuation errors together are 0.95% of the final model's errors (about 0.04 of its 4.31 CER points).

## 5. Final count

| | Pieces |
|---|---|
| Before any drops (about) | 10,007,080 |
| Dropped by special-case rules | −658,181 |
| Dropped: over 384 characters | −28,366 |
| Dropped: bad length ratio | −7,677 |
| **Training pieces** | **9,312,856** |

(Documents skipped for line counts, and the cut-off last lines, are not in these figures.)

## 6. Answer keys (dev and internal test)

Answer keys are **whole documents, not cut**, so CER is measured on the full rebuilt document. `make_test_like()` makes them look like the hidden test: removes emojis, Arabic words in the Franco and English words in the Arabic (each from both sides), writes Arabic-Indic digits and Arabic punctuation. Nothing else is cleaned.

Left out of the keys:

| Reason | Dev | Internal test |
|---|---|---|
| Different line counts (broken pairs) | 223 | 224 |
| Franco mostly Arabic | 56 | 67 |
| Another script | 8 | 11 |
| **Documents left in the key** | **1,713** | **1,698** |

Broken documents alone were 5.15 of the old 10.00 CER points on dev.

## 7. Cutting at prediction time (Franco only)

Code: `cut_for_prediction()` in `src/no2ta/pieces.py`. Nothing can be skipped here.

1. Split at line breaks and sentence ends, remembering what was between the pieces.
2. If a piece is still over 384: cut after the last comma before the limit (if it is past the middle), else at the last space, else exactly at 384.
3. Translate each piece and glue them back with the same spaces and line breaks.

`--cut balanced` changes only step 2: it cuts into roughly equal parts, so there is no tiny last fragment. On the 161 dev documents without line breaks, CER went from 5.81% to 5.77%.

Illustration with the limit set to 30 instead of 384:

`ana ro7t el gam3a w ba3den rawa7t`

| Method | Pieces |
|---|---|
| default | `ana ro7t el gam3a w ba3den` + `rawa7t` |
| balanced | `ana ro7t el gam3a` + `w ba3den rawa7t` |

## 8. "Why" questions

**Why skip mismatched documents instead of fixing them?** We don't know where the extra or missing line is, and a wrong pair teaches the model something false. That is worse than a missing pair.

**Why not join the last line to make the counts equal?** It works only if the problem is in the last line. A split in the middle still shifts every pair after it, and if the Franco is cut off (the common case), the joined Arabic has text the Franco never wrote.

**Why not split on punctuation only?** Much text has no punctuation, so pieces would be too long; one missing period would shift everything after it, with no line breaks to stop it; and cut-off Franco still wouldn't match. We did not test it.

**Could mismatched documents be rescued?** We measured one way: pair sentences across the whole document when both sides have the same total number. It worked for only 2,123 documents (49,016 pieces, 0.5% more data), so we didn't use it. A sentence-alignment method (such as Gale-Church) could do better; future work.

**How much would recovering dropped data have helped?** *Estimate, not measured:* under 0.05 CER points. At most about 15% more data, of the messiest kind; we weren't short of data, and the big model was limited mostly by training time.
