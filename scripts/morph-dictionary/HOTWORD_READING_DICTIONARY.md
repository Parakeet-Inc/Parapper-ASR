# Hotword reading dictionary

The desktop Hotword editor embeds three compact exact-lookup tables. They are
input assistance only; the ASR server and decoder do not load them.

Sources used for the checked-in artifacts:

- SudachiDict Full 20260723 source CSVs from
  `https://sudachi.s3.ap-northeast-1.amazonaws.com/sudachidict-raw/v1/20260723/`
  (Full = small + core + notcore). The source archives have the following
  SHA-256 hashes.
  - `small_lex.zip`: `e49936daef64043657752eb9f4ada912cf0316e26dd158a6200c770e2f93e706`
  - `core_lex.zip`: `d8ed376d8ff368226314a43151ab02591378dd344bff017d8a93ae9839212edf`
  - `notcore_lex.zip`: `75aa2d8cb855c7a44a326dc9f43f78cb6dc881caccb996e7559e2513b69cb0e1`
- CMUdict commit `74790861f652b15e4ac49015a90074ad62a27690`, `cmudict.dict`
  SHA-256
  `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22`

Unzip the three archives and run this command to regenerate the embedded assets.

```text
cargo run --release -p parapper-morph-dictionary \
  --bin build_hotword_reading_dictionary -- \
  <small_lex.csv> <core_lex.csv> <notcore_lex.csv> \
  <cmudict.dict> src-tauri/resources/hotword-reading
```

A `sudachi-cli dump <system_full.dic> winfo` file has the same columns and can
be used as the Sudachi source. The builder skips the header, decodes source
escapes (`\u002c` → `,`), and uses the headword or the index form if the
headword is empty. Reference-only rows have a negative connection ID and a
placeholder cost of 0. Their readings rank after ordinary entries. These
inputs reproduce all three checked-in assets byte for byte.

The builder retains Kanji-containing Full surface forms as the Japanese baseline.
It also applies NFKC and lowercase normalization to Full, retaining exact ASCII
surface forms with kana readings. Sudachi duplicates are ranked by word cost.
The English table keeps up to three readings and the kanji table keeps every
reading in cost order. The Hotword editor shows up to three suggestions.
This makes entries such as
`GitHub -> ギットハブ` dictionary-derived without an application-specific override.
CMUdict retains up to two pronunciations per exact word for unknown-English
fallback. The runtime deliberately does not split CamelCase, hyphens, or other
unspaced compounds. It keeps the decompressed TSV plus 32-bit line offsets and
uses binary search, instead of expanding more than one million Kanji entries
into a `HashMap`.

The CMU fallback is intentionally a baseline, not a claim of canonical Japanese
spelling. It maps American-English phonemes to Japanese morae. At a word edge,
a voiceless stop or affricate after an ARPAbet lax vowel is geminated; voiced
obstruents and consonants after tense vowels are not. Word-internal gemination
is not guessed because its conditioning is more context-sensitive. Known
Japanese spellings from Sudachi Full always take precedence.

When both Sudachi Full and CMUdict miss an alphabetic word, the runtime offers
editable spelling-based candidates. The baseline handles common English chunks
(`tion`, `sion`, `ph`, `sh`, `ch`, `th`, `ck`, `qu`), vowel groups, silent final
`e`, soft `c`/`g`, intervocalic `s`, consonant codas, and short letter-name
candidates. It does not split CamelCase, hyphens, or underscore compounds.

The diagnostic sweep is reproducible with:

```text
cargo test -p parapper evaluate_spelling_rules_against_sudachi_full_known_readings \
  --lib -- --ignored --nocapture
```

Against 60,214 alphabetic Sudachi Full 20260428 entries, spelling-only Top-1
exact match was 19.90%, Top-k exact match was 27.39%, and micro CER was 44.01%. For the
39,779 entries missing from CMUdict, Top-1 was 19.48%, Top-k was 29.24%, and
micro CER was 45.72%. These candidates are input assistance, not automatic
canonical readings.
