"""The open-license fonts (Google Fonts, OFL or Apache) for the card letters, split once and for all.

Training decks use `train`. `dev` letters are for choosing settings. `test` letters are on the new test
decks only, which are opened by the scoring run. The split is drawn by a fixed seed, plain and serif
fonts apart. Arimo, and Liberation Sans, its copy, are in no list: the two published test decks are set in it.

    python scripts/tablegen/fonts.py --out art        # writes art/fonts, art/fonts_dev, art/fonts_test
"""
import argparse
import random
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://raw.githubusercontent.com/google/fonts/main/"
FIRST = """ofl/bebasneue/BebasNeue-Regular ofl/anton/Anton-Regular ofl/arvo/Arvo-Bold ofl/abrilfatface/AbrilFatface-Regular
ofl/ptserif/PT_Serif-Web-Bold ofl/crimsontext/CrimsonText-Bold ofl/oswald/Oswald[wght] ofl/playfairdisplay/PlayfairDisplay[wght]
apache/robotoslab/RobotoSlab[wght] ofl/archivonarrow/ArchivoNarrow[wght] ofl/bitter/Bitter[wght]""".split()
PLAIN = """inter/Inter[opsz,wght] roboto/Roboto[wdth,wght] opensans/OpenSans[wdth,wght] lato/Lato-Regular montserrat/Montserrat[wght]
poppins/Poppins-Regular nunito/Nunito[wght] worksans/WorkSans[wght] sourcesans3/SourceSans3[wght] publicsans/PublicSans[wght]
ibmplexsans/IBMPlexSans[wdth,wght] dmsans/DMSans[opsz,wght] rubik/Rubik[wght] karla/Karla[wght] barlow/Barlow-Medium
cabin/Cabin[wdth,wght] heebo/Heebo[wght] firasans/FiraSans-Regular manrope/Manrope[wght] figtree/Figtree[wght] mulish/Mulish[wght]
archivo/Archivo[wdth,wght] instrumentsans/InstrumentSans[wdth,wght] schibstedgrotesk/SchibstedGrotesk[wght]
spacegrotesk/SpaceGrotesk[wght] varelaround/VarelaRound-Regular robotocondensed/RobotoCondensed[wght]
barlowcondensed/BarlowCondensed-SemiBold fjallaone/FjallaOne-Regular questrial/Questrial-Regular didactgothic/DidactGothic-Regular
jost/Jost[wght] hankengrotesk/HankenGrotesk[wght] albertsans/AlbertSans[wght] outfit/Outfit[wght]""".split()
SERIF = """merriweather/Merriweather[opsz,wdth,wght] lora/Lora[wght] librebaskerville/LibreBaskerville[wght] ebgaramond/EBGaramond[wght]
sourceserif4/SourceSerif4[opsz,wght] rokkitt/Rokkitt[wght] librebodoni/LibreBodoni[wght] domine/Domine[wght]
crimsonpro/CrimsonPro[wght]""".split()


def split():
    rng = random.Random(2412)
    out = {"train": list(FIRST), "dev": [], "test": []}
    for names, dev, test in ((PLAIN, 3, 5), (SERIF, 1, 1)):
        names = ["ofl/" + n for n in names]
        rng.shuffle(names)
        out["dev"] += names[:dev]
        out["test"] += names[dev:dev + test]
        out["train"] += names[dev + test:]
    return out


def stem(name):
    return name.split("/")[-1].split("[")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("art"))
    a = ap.parse_args()
    jobs = [(n, a.out / ("fonts" if k == "train" else f"fonts_{k}") / f"{stem(n)}.ttf") for k, v in split().items() for n in v]

    def get(job):
        name, f = job
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            data = urllib.request.urlopen(URL + urllib.parse.quote(name) + ".ttf", timeout=60).read()
            f.write_bytes(data)
        return f
    print(len(list(ThreadPoolExecutor(8).map(get, jobs))), "fonts")


if __name__ == "__main__":
    main()
