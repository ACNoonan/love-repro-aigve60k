## Claim 6 — 20-task taxonomy — **CONFIRMED**

**Paper:** the 20-task taxonomy includes categories such as **Object, Color, Counting, Texture, Position, HOI, Face, Emotion, OCR, and Complex** multi-attribute tasks (Appendix C, Table 6).

**What I did:** read the `tag` field of every prompt in the released `prompt_video3050.jsonl` (3,050 prompts) and tallied categories (`analyze_dataset.py`).

The file carries 26 raw tag strings → **24 after case-normalization** (`HOI`≡`hoi`, `World Knowledge`≡`world knowledge`), which realize the paper's 20-dimension taxonomy. **All 10 categories named in Claim 6 are present**, each with its own prompts:

| Claim-6 category | Present | # prompts | Released tag(s) |
|---|---|---|---|
| Object | ✅ | 262 | object, single_class, two_class |
| Color | ✅ | 253 | colors, color_attr |
| Counting | ✅ | 122 | counting |
| Texture | ✅ | 92 | texture |
| Position | ✅ | 102 | position |
| HOI | ✅ | 263 | hoi / HOI |
| Face | ✅ | 107 | face |
| Emotion | ✅ | 120 | emotion |
| OCR | ✅ | 44 | ocr |
| Complex | ✅ | 457 | complex |

Full released tag distribution (case-normalized): complex 457, hoi 263, colors 153, imagination 147, human 138, scene 125, counting 122, emotion 120, face 107, motion_direction 107, position 102, direction 102, single_class 100, color_attr 100, two_class 99, style 96, texture 92, world_knowledge 106, event_order 83, view 180, linguistic_structures 74, shapes 70, object 63, ocr 44.

The exact 20 canonical names in Table 6 are a grouping of these tags (e.g. single_class+two_class+object → *Object*; colors+color_attr → *Color*; direction+motion_direction → *Motion Direction*). The taxonomy and every named example category reproduce exactly from the release.
