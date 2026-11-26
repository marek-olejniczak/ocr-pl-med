# Wygenerowane zbiory danych

Jeden wiersz na zbiór. Karta z pełnymi ustawieniami leży w folderze
zbioru jako `dataset_card.json` (foldery z danymi nie są w repo).

| Data | Nazwa | Commit | Seed | Obrazy | Anotacje | Notatka |
|---|---|---|---|---|---|---|
| 2026-07-27 | 12k_records | 2b208f2 | 2026 | 12000 | 664860 | przed artefaktami i wlasnymi czcionkami; folder zmieniony z dataset_v2 |
| 2026-07-28 | 20k_records | bffdb27* | 2027 | 20008 | 1089766 | 61 szablonow, pieczatki+marker+kreski, 15 czcionek |
| 2026-07-28 | ocr_20k | bffdb27* | 2027 | 20000 | 19044 | 20k linii, 15 czcionek, slownictwo medyczne |
| 2026-07-29 | ocr_800k | f2d0651* | 2028 | 800000 | 760066 | 800k linii, 15 czcionek, slownictwo medyczne, etykiety zapisywane na biezaco |
| 2026-09-11 | noA_200k | df73563* | 2030 | 200000 | 190121 | ablacja: bez grupy A (tresc: short_words, caps, arrows_bullets, anatomy_vocab) |
| 2026-09-11 | noB_200k | df73563* | 2030 | 200000 | 189986 | ablacja: bez grupy B (kadr i tlo: neighbour_glyphs, grid_paper) |
| 2026-09-11 | noC_200k | df73563* | 2030 | 200000 | 190016 | ablacja: bez grupy C (degradacja: morphology, elastic, phone_photo) |
| 2026-09-11 | v2_200k | df73563* | 2030 | 200000 | 189809 | ablacja: punkt odniesienia, wszystko wlaczone |
| 2026-09-11 | v2_800k | df73563 | 2029 | 800000 | 759910 | generator v2, wszystko wlaczone; model wlasciwy (faza 2) |
| 2026-10-07 | no_anatomy_vocab_200k | aa87419* | 2030 | 200000 | 190121 | ablacja rodzin: bez anatomy_vocab |
| 2026-10-07 | no_arrows_bullets_200k | aa87419* | 2030 | 200000 | 190086 | ablacja rodzin: bez arrows_bullets |
| 2026-10-07 | no_caps_200k | aa87419* | 2030 | 200000 | 189871 | ablacja rodzin: bez caps |
| 2026-10-07 | no_elastic_200k | aa87419* | 2030 | 200000 | 189943 | ablacja rodzin: bez elastic |
| 2026-10-07 | no_grid_paper_200k | aa87419* | 2030 | 200000 | 190114 | ablacja rodzin: bez grid_paper |
| 2026-10-07 | no_morphology_200k | aa87419* | 2030 | 200000 | 189842 | ablacja rodzin: bez morphology |
| 2026-10-07 | no_neighbour_glyphs_200k | aa87419 | 2030 | 200000 | 189963 | ablacja rodzin: bez neighbour_glyphs |
| 2026-10-07 | no_phone_photo_200k | aa87419* | 2030 | 200000 | 189922 | ablacja rodzin: bez phone_photo |
| 2026-10-07 | no_short_words_200k | aa87419* | 2030 | 200000 | 190020 | ablacja rodzin: bez short_words |
| 2026-11-01 | v3_base_200k | - | 2031 | 200000 | 189955 | generator v3 pilot: odniesienie, v2 bez rodzin glifow (line seeds) |
| 2026-11-01 | v3_no_diacritic_placement_200k | - | 2031 | 200000 | 189955 | generator v3 pilot: bez diacritic_placement |
| 2026-11-03 | v3_200k | 58ecfda* | 2031 | 200000 | 189955 | generator v3 pilot: v2 + cursive_joins, glyph_variants, diacritic_placement |
| 2026-11-03 | v3_no_cursive_joins_200k | 58ecfda* | 2031 | 200000 | 189955 | generator v3 pilot: bez cursive_joins |
| 2026-11-03 | v3_no_glyph_variants_200k | 58ecfda* | 2031 | 200000 | 189955 | generator v3 pilot: bez glyph_variants |
| 2026-11-23 | v4_200k | 6197c3c* | 2032 | 200000 | 190173 | generator v4: 50 fontow odrecznych, ligatury, linia pisma, naturalne odstepy, rowna wysokosc liter, rysowane < >, 15% krotkich slow, strzalki -> |
| 2026-11-26 | v5_200k | 1a3cfa2* | 2033 | 200000 | 190122 | generator v5: v4 + 20% linii fontami Google (26), reszta 50 fontow odrecznych po rowno |
