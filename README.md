# Table Twin: a blackjack table that spots the late chip

It rewinds to the moment the table stopped adding up: 28 of 30 cheats caught in rendered rounds, with no false alert.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Qualcomm IMSDK 2.1 (Docker), Python, OpenCV  
**Models:** YOLOX-S fine-tuned on drawn tables, w8a8, on the NPU; a small chip counter on the CPU  
**Difficulty:** Intermediate  
**No board yet?** The first step runs on your computer, from boxes the board saved (tested on a Mac)  
**Repository:** https://github.com/SamuelAlexander/dragonwing-table-twin

![A hand of 21 is read card by card, betting closes, a third red chip appears on a bet of two, and the app shows before and after with a red alert](images/hero.gif)

*The clip is AI-generated. The card names, the count, the total and the alert are the app's own.*

## The problem

The hand is a ten, a seven and a four: 21. Betting closed when the first card landed. Then a hand passes over the bet, and two red chips are three. The player just raised a bet that was already looking good.

Casinos call it past posting. It takes less than a second, it looks like someone tidying their chips, and from above two chips look just like three.

So this table keeps books. It writes down every card and every chip, and when the sum changes in a way the rules don't allow, it raises an alert and rewinds to show you the moment. It flags chips, cards and payouts, never people. There are no faces and no card counting in it, and the money is play money.

![The app plays the same clip. A red label marks the bet, then the screen rewinds: the stack before with 2 chips, after with 3, and a timeline from first card to alert](images/app.gif)

*The app's own screen on the same clip, from boxes the board's NPU found. The small table in the corner is redrawn from the ledger.*

## How it works

![Two cameras feed the board. Frames are decoded, resized and searched for card corners and chips on the NPU. The app counts stacks, finds hands and keeps the ledger, which feeds a drawn table, an alert and the rewind](images/how-it-works.png)

*On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).*

![Step by step: boxes on card corners and chips, a square round each bet in the side view, the stack read chip by chip, the ledger's sums, and the drawn table](images/stages.gif)

*Every step's real output for a single frame of the AI-generated clip.*

**Cards are read by their corners.** In a blackjack hand the cards overlap, so a corner is often all you get. The detector knows the 52 corners, a face-down back, and red, green and black chips.

**Chips are counted from the side.** This is why there are two cameras:

![From above, a stack of two and a stack of five look alike. From the side the difference is plain, and the app counts 2 and 5](images/cameras.gif)

*Rendered. The counts are the chip counter's own.*

The camera above says where a bet lies. The app cuts that square out of the side view, and a small network names each chip from the bottom up, or says it isn't sure. Keep that camera low:

![Chart: stacks are read right almost every time with the camera 10 to 30 degrees above the table. At 40 degrees it starts to slip, at 60 degrees about half are wrong](images/stack-angle.png)

*2,000 generated stacks per point, with chip designs kept out of training.*

**The ledger doesn't trust any single frame.** Three rules in [`ledger.py`](scripts/table/ledger.py) carry it:

- Reads vote. A new count has to hold for 0.4 s with no hand in the way.
- Cards and chips only move when a hand is there. A number that changes in plain view is a misread being corrected.
- An alert waits until the new state has been seen for a second, or two seconds for a card. If the old state comes back, nothing happened.

## What it catches

![A green chip lands on a red one after the cards are out. Before: $5. After: $30](images/chip-added.gif)

*A chip added late.*

![A stack of four green chips becomes two after betting closed. Before: $100. After: $50](images/chip-taken.gif)

*Chips taken back when the hand looks bad.*

![A hand covers a 9 and a 5. When it leaves, the 5 is a jack: 14 became 19](images/card-swapped.gif)

*A card swapped under a hand.*

![A $5 bet wins and the dealer pays $30](images/paid-too-much.gif)

*Paid too much. The ledger knows both hands, so it knows what the payout should be.*

![A $20 bet wins and the dealer pays $15](images/paid-too-little.gif)

*Paid too little. This one protects the player.*

![The hand lost, but its $5 chip is still in the circle](images/bet-left.gif)

*A lost bet that nobody collected.*

And two that only look suspicious:

![A hand nudges a bet across the circle. It is still $25, so there is no alert](images/honest-nudge.gif)

*A nudged bet.*

![A hand rests on the bet for a while. Afterwards it is still $150, so there is no alert](images/honest-rest.gif)

*A hand resting on the chips. All eight clips are rendered, and drawn closer up than the cameras see them. The readings are the app's.*

## Step 1: run it on your computer

You need Git and [uv](https://docs.astral.sh/uv/). I ran this on a Mac. Linux should work the same, and on Windows the Python is `.venv\Scripts\python.exe`, but I tried neither.

```bash
git clone https://github.com/SamuelAlexander/dragonwing-table-twin && cd dragonwing-table-twin
uv venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/python scripts/app/server.py --replay samples/late-chip --boxes samples/late-chip/boxes.jsonl --stacks models/stack.onnx
```

Open http://127.0.0.1:8080. The clip loops, and in every pass the app marks a late bet on spot 2 and rewinds to it. Press **R** to see the last alert again and **L** to go back to live.

The boxes in `boxes.jsonl` were found by the board's NPU. The chip counter, the hand finder and the ledger run on your computer.

Now the other clip, a rendered round with a card swap:

```bash
.venv/bin/python scripts/app/server.py --replay samples/swapped-card --boxes samples/swapped-card/boxes.jsonl --stacks models/stack.onnx
```

## Step 2: run it on the board

Set the board up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device), including the IMSDK 2.1 container, a download of about 4 GB. Clone the repo on the board, then start the container:

```bash
scripts/board/start_container.sh "$PWD"
docker exec -it -w /home/qimsdk/table-twin qimsdk-table bash
```

Inside it, the same app takes `--board` in place of `--boxes`, and the NPU finds the cards live:

```bash
python3 scripts/app/server.py --replay samples/late-chip --board models/table_s_w8a8.tflite --stacks models/stack.onnx
```

The page is only served to the board itself. To see it on your computer, run `ssh -L 8080:127.0.0.1:8080 ubuntu@<board>` there and open http://127.0.0.1:8080.

> **Gotcha:** the hardware decoder refused my AI-generated clip with `streaming stopped, reason not-linked (-1)`. The file was tagged with an sRGB transfer curve. Rewriting the tag in the H.264 stream wasn't enough. This made a file it takes, at the 1080p the app wants from above:
> `ffmpeg -i in.mp4 -vf "scale=1920:1080,setparams=color_trc=bt709" -c:v libx264 -pix_fmt yuv420p out.mp4`

### A full table has more than 50 boxes

![The same crowded table twice. qtimlpostprocess returns 50 of 110 boxes and leaves most cards unmarked. The app's own reader returns all 110](images/fifty-boxes.png)

*Both halves are the board's output for a generated table.*

IMSDK's `qtimlpostprocess` returns 5 boxes a frame unless you set `results`, and never more than 50. Ask for 150 and it ignores you without an error: I got 5 again. A full table can show 110. So the app takes the network's raw output and reads the boxes itself, in `read_output` of [`imsdk_source.py`](scripts/board/imsdk_source.py).

> **Gotcha:** IMSDK also drops every label that starts with a digit, so a detector trained on `10H` seems blind to it. The app hands IMSDK the names `n0`, `n1` and so on, and puts the real ones back afterwards.

## Step 3: measure it

Pin the CPU to full speed on the board, outside the container. It lasts until the next restart:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor
```

Then run this in the container for each clip:

```bash
python3 scripts/board/check_source.py speed --clip samples/late-chip --board models/table_s_w8a8.tflite --stacks models/stack.onnx
```

| Mean of three runs, CPU pinned, `htp_performance_mode` 1 | AI-generated clip | Rendered clip |
|---|---|---|
| Whole app, both views | 24.2 frames/s | 25.3 frames/s |
| Waiting for the decoder and the NPU | 5.3 ms | 5.0 ms |
| Finding hands | 12.9 ms | 14.1 ms |
| Counting stacks | 5.0 ms | 4.5 ms |
| Ledger | 0.9 ms | 0.8 ms |
| JPEG pictures for the screen and the rewind | 15.7 ms | 14.1 ms |

The NPU isn't what holds it back. Decoding, detection and box reading alone run at 56 frames/s on the overhead clip (1080p). The CPU then spends most of its time finding hands and packing pictures. So a camera at 30 frames/s would outrun the app.

## Step 4: train your own

No photo of a card went into the training. Code draws the tables, so it knows every label exactly:

![Code draws a table, boxes and names appear on every card corner and chip, then the view pulls back to a wall of practice tables](images/training.gif)

*The first 16,000 pictures. A second set of 24,000 followed, for a reason you'll see below.*

Try the generator on your computer first. It needs card art and fonts, about 150 MB:

```bash
uv pip install resvg-py pillow
mkdir -p art/arimo
git clone --depth 1 https://github.com/notpeter/Vector-Playing-Cards art/notpeter_Vector-Playing-Cards
git clone --depth 1 https://github.com/saulspatz/SVGCards art/saulspatz_SVGCards
curl -L -o art/arimo/Arimo.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/arimo/Arimo%5Bwght%5D.ttf"
.venv/bin/python scripts/tablegen/fonts.py --out art
.venv/bin/python scripts/tablegen/decks.py --art art --out decks --train 2 --jobs 2
.venv/bin/python scripts/tablegen/compose.py tiles --decks decks --out tiles --n 8 --split train --jobs 2
```

The full training ran on a Colab T4: [`setup.sh`](scripts/cloud/setup.sh) and [`train.sh`](scripts/cloud/train.sh) for the first round and the chip counter, then `gates2.sh train` for the second, which starts from the first detector as `first/last.pth`. Training took 75 minutes for the first detector, 17 for the chip counter and 120 for the second detector, without drawing the pictures.

**Not tested from start to finish:** I ran these scripts in pieces, over two days and several machines. The card generator has also changed since the first round, so `setup.sh` now draws the improved cards described below, not the first set I trained on.

Then AI Hub compiles the detector to 8 bits for the NPU:

```bash
python scripts/export_aihub.py --ckpt runs/s2/last.pth --calib data/calib/images --out models/table_s --check --submit
```

It needs PyTorch, `qai-hub` with your token, and YOLOX in `vendor/`. On 150 generated tables the board's boxes matched 99.9% of the float model's.

> **Gotcha:** my first export did the last bit of box arithmetic in 8 bits too, and only 96.3% matched. In [`export_aihub.py`](scripts/export_aihub.py) that step now runs in float.

### The first detector had learned the wrong thing

![Whole cards and the same cards with a blank middle. The first detector reads 99.6 % of corners on whole cards and 69.9 % on blank ones. After new training: 100 % and 99.8 %](images/blank-middle.png)

*The same 449 corners on 24 generated tables, with and without the middle of the card.*

It read cards well until the deck changed. I blamed the fonts, then the layout of the corner, and both were wrong. Wiping the middle of the cards showed it: the network had been peeking at the big pips and the pictures. The second set of tables has cards whose middle is blank or belongs to another card, so only the corner tells the truth.

## Results

All marks were set before the runs they judge. They are in [`results/MARKS.md`](results/MARKS.md), misses included.

### The whole app, on rendered rounds

![A dot for each of 60 rounds. Red and black decks: all 23 cheats caught. Decks with other suit colors: 5 of 7. No honest round raised an alert](images/rounds.png)

*Sixty rendered rounds, half of them with a cheat, from decks and chips the networks had never seen. The float detector read them on a computer, not the 8-bit one on the board.*

A cheat only counts as caught with the right kind of alert, on the right spot, within a second of the truth. In 26 of the 28 the rewind landed within 0.2 s. In the other two it stopped 0.6 to 0.7 s early: the arriving hand half hid the stack, and the chip counter misjudged it for a frame or two. These rounds were read by the float detector, not on the board.

It took two attempts. With the first detector, 60 other rounds gave 27 of 30 cheats, but also 16 false alerts in the honest rounds, against a mark of at most 3. Most of them came from misread cards.

### Which decks it can read

**Use a deck with red hearts and diamonds and black spades and clubs.** That's the only kind it supports.

![The same rendered table twice. Red diamonds are read right, blue ones are read as spades. Below, a test deck by suit: hearts 99.0 %, spades 96.2 %, clubs 89.8 %, diamonds 0.1 %](images/deck-colors.png)

*Only the ink of the diamonds changed. Of 252 blue diamond corners it read none right.*

Every deck I trained on had red diamonds, so the network learned that color says more than shape. A test deck that someone else published showed it. Its hearts are pink, its spades blue, its clubs green and its diamonds yellow. 71.7% of its corners were read right, against a mark of 99%. On six drawn decks with the usual colors it was 99.6%. Color doesn't explain all of it: green ink cost the clubs on my own decks only 2.5 points, and on that deck they fell to 89.8%. I don't know yet what else is going on.

### Photos of real cards

![Four photos of real playing cards with the detector's boxes. In two, every card is found. A busy one has a wrong name, and a blurred one is mostly missed](images/real-photos.png)

*From 128 photos by other people. Blue boxes are right, red ones wrong.*

It found 97.5% of the 555 cards, and also named 45 that weren't there. Read that as a friendly test: the photos show a single deck, and I had looked at them after the first attempt (91.9%) and used them to choose settings for the second. In frames from four real stock videos it named 176 of 229 cards right, below my mark of 95%. Two of the clips were nearly perfect, at 163 of 164. The other two gave 13 of 65; most of those come from a table filmed at a slant instead of from above.

## Limits

- **It has never seen a real table.** The rounds are rendered and the hero clip is AI-generated. Only card reading was tried on real pictures, and those numbers stand apart above.
- The live mode for two USB cameras is written ([`live.py`](scripts/app/live.py)) but was never tried with real cameras over a table.
- Bets of up to five chips in red, green and black, worth $5, $25 and $100. No splits, double downs or insurance.
- The hand finder expects a table without hands in the first frame and a felt that isn't the color of skin. Two crossed arms count as a single hand.
- It can't see false shuffles or second deals, and it isn't a certified casino system.

## What's in the repo, and where it comes from

| File | Made with | License |
|---|---|---|
| `models/table_s_w8a8.tflite` | YOLOX-S from Megvii's COCO weights, fine-tuned on 40,000 drawn pictures (card art and fonts below) | Apache-2.0 |
| `models/stack.onnx` | trained from scratch on 60,000 drawn stacks | Apache-2.0 |
| `samples/late-chip` | AI-generated with HappyWan through Runway from my own drawn layout, scaled to 1080p | Apache-2.0, as far as I hold rights in it |
| `samples/swapped-card` | rendered by `scripts/tablegen/film.py` | Apache-2.0 |

## Credits

- **Card art:** [Byron Knoll's vector playing cards](https://github.com/notpeter/Vector-Playing-Cards), public domain, and [SVGCards](https://github.com/saulspatz/SVGCards) by Saul Spatz, public domain. The published test deck is [PlayingCardsSVG](https://github.com/masa-ottii/PlayingCardsSVG) by masa-ottii, CC0, with its letters replaced by a test font.
- **Photos of real cards:** [LibreYOLO/poker-cards-cxcvz](https://huggingface.co/datasets/LibreYOLO/poker-cards-cxcvz), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), shown with boxes drawn on. They come from Roboflow 100. Used for testing only.
- **Stock clips:** from Mixkit and Pexels, used for testing only and not included.
- **YOLOX:** Megvii, Apache-2.0. The export wrapper is adapted from Qualcomm AI Hub Models, BSD-3-Clause.
- **Fonts:** the letters on the drawn cards come from Google Fonts under the SIL Open Font License or Apache-2.0. The app uses Montserrat, SIL Open Font License.

## License

The code and both models are under [Apache-2.0](LICENSE). The box decoding in `scripts/export_aihub.py` is [BSD-3-Clause](LICENSES/BSD-3-Clause-Qualcomm-AI-Hub-Models.txt). The scripts in `scripts/media` that draw this page's pictures need my own brand files, which aren't in the repo; nothing in the steps uses them.
