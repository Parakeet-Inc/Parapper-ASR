# Hotword reading dictionaries

This notice and the complete Apache License 2.0 text in
`LICENSE-APACHE-2.0.txt` are bundled with Parapper and are displayed in
Settings > Licenses > Built-in hotword reading dictionary notices.

`sudachi-en-readings.tsv.zst` is a filtered derivative of SudachiDict Full
20260723 (the small, core and notcore source lexicons). Only ASCII surface
forms and their kana readings are retained.
`sudachi-kanji-readings.tsv.zst` is a filtered derivative of SudachiDict Full
20260723. Only surface forms containing Kanji and their kana readings are retained.
SudachiDict is distributed under the Apache License 2.0 and contains data from
UniDic and NEologd. The upstream legal notices remain authoritative:

- https://github.com/WorksApplications/SudachiDict/releases/tag/v20260723
- https://sudachi.s3.ap-northeast-1.amazonaws.com/sudachidict-raw/v1/20260723/
- https://github.com/WorksApplications/SudachiDict/blob/develop/LEGAL
- https://www.apache.org/licenses/LICENSE-2.0

UniDic portions are Copyright (c) 2011-2013, The UniDic Consortium. They may be
redistributed and used in source and binary forms, with or without
modification, provided that the copyright notice, conditions, and disclaimer
are retained. Neither the UniDic Consortium nor its contributors may be used
to endorse derived products without permission. The data is provided "AS IS",
without express or implied warranties; the copyright holders and contributors
are not liable for damages arising from its use.

NEologd portions are Copyright (C) 2015-2019 Toshinori Sato (@overlast). See
the upstream LEGAL file above for the complete acknowledgements and terms of
the language resources incorporated by NEologd.

`cmudict-arpabet.tsv.zst` is derived from CMUdict commit
`74790861f652b15e4ac49015a90074ad62a27690`. The Carnegie Mellon Pronouncing
Dictionary is Copyright (C) 1993-2014 by Carnegie Mellon University. Its use
for research or commercial purposes is completely unrestricted. This notice
acknowledges its origin as requested by the maintainers.

Generated artifact SHA-256:

- `sudachi-en-readings.tsv.zst`:
  `107f039ddd5c8bc3b7ee924404be653140e4084ba72baef48c0bfa1611b46eac`
- `sudachi-kanji-readings.tsv.zst`:
  `3e7917e7b86d1c612231e5155d7070f86189a6b675def3819b481719ad32451f`
- `cmudict-arpabet.tsv.zst`:
  `7a7c9f2b779fc9cc5981286c86e3901df3ccbd715ca8630c2e34f02d2c61e341`
