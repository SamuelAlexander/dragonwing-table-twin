# The pass marks, and what came out

Every mark was written down before the run it judges, and none was loosened afterwards. "Drawn", "rendered", "AI-generated" and
"real" are kept apart: a pass on one says nothing about the next.

| What | Data | Mark | Result | Verdict | File |
|---|---|---|---|---|---|
| Card corners read right, planned camera height (2.13 px per mm) | drawn, 200 tables, six decks with letters kept out of training | 99 % | 99.6 % | passed | `gates2/final_drawn_ppm2.13.json` |
| The same with 25 % fewer pixels per mm | drawn, 200 tables, the same six decks | 97 % | 98.7 % | passed | `gates2/final_drawn_ppm1.60.json` |
| Card corners read right, planned camera height | drawn, 200 tables, a deck published by someone else, other suit colors | 99 % | 71.7 % | **missed** | `gates2/final_published_ppm2.13.json` |
| The same with 25 % fewer pixels per mm | drawn, 200 tables, the published deck | 97 % | 55.7 % | **missed** | `gates2/final_published_ppm1.60.json` |
| Cards found in photos of a real deck | real, 128 photos, 555 cards | 95 % | 97.5 % | passed | `gates2/real_853.json` |
| Cards named right in stock clips, corners 20 px or taller | real, 229 cards in four clips | 95 % | 76.9 % | **missed** | `gates2/stock_cards.json` |
| The board's 8-bit boxes against the float model's | drawn, 150 tables | 98 % matched | 99.9 % | passed | `gates2/gate2_second_detector.json` |
| Chip stacks read right, chip designs kept out of training | drawn, 2,000 stacks at 15 degrees | 95 % | 99.9 % | passed | `gates/gate3_stacks_generated.json` |
| Cheats caught: right kind, right spot, within 1 s | rendered, 30 rounds | 80 % | 28 of 30 | passed | `gates2/rounds_hands_found.json` |
| False alerts in honest rounds | rendered, 30 rounds | at most 3 | 0 | passed | `gates2/rounds_hands_found.json` |
| Rewind within 0.2 s of the cheat | rendered, the 28 caught | 90 % | 26 of 28 | passed | `gates2/rounds_hands_found.json` |
| Late chip dated within 0.2 s, and no other alert | AI-generated, a single pair of clips | yes or no | 0.17 s, no other | passed | `gates/generated_pair.json` |

The detector is the second one. The first missed the 99 % mark on every test deck (`gates/gate1_*.json`), because it had learned to look
at the middle of the card. The causes are in `diagnosis/gate1_causes.json`; the second detector learned from cards whose middle can't be trusted.
The final test decks were opened once, after training had ended.

## The first attempt, 24 December

The same marks, with the first detector. The rounds were 60 others, with other seeds.

| What | Data | Mark | Result | Verdict | File |
|---|---|---|---|---|---|
| Cards found in photos of a real deck | real, 128 photos | 95 % | 91.9 % | **missed** | `gates/gate1_real_853.json` |
| The board's 8-bit boxes against the float model's | drawn, 150 tables | 98 % matched | 96.3 % | **missed** | `gates/gate2_run1_all8bit.json` |
| Cheats caught: right kind, right spot, within 1 s | rendered, 30 rounds | 80 % | 27 of 30 | passed | `gates/rounds_hands_found.json` |
| False alerts in honest rounds | rendered, 30 rounds | at most 3 | 16, in 11 of the rounds | **missed** | `gates/rounds_hands_found.json` |
| Rewind within 0.2 s of the cheat | rendered, the 27 caught | 90 % | 26 of 27 | passed | `gates/rounds_hands_found.json` |

The real photos had been looked at after this attempt and helped to choose settings for the second, so the 97.5 % above is not a blind test. They show a single deck.

Never tried: a real table, with real chips and real cameras.
