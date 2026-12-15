"""
What makes a YouTube video popular? Predicting views with web scraping and machine learning.

Script version of youtube_engagement_project.ipynb: the same code, with shorter comments.
The notebook contains the full explanations and the interpretation of every result.

Repository (code, data and website): https://github.com/Sergwerty/youtube-views-prediction-ml

Run from the project folder:  python youtube_engagement_project.py
Figures are saved to figures/ and result tables to data/. Set SHOW_PLOTS = True to also open every figure.
"""

# ==============================================================================
# What are regression, classification and clustering?
# ==============================================================================

# ==============================================================================
# What we'll end up with
# ==============================================================================

# ==============================================================================
# 1. Going through the 6 step ML framework
# ==============================================================================

# ==============================================================================
# 1.1 Problem definition
# ==============================================================================

# ==============================================================================
# 1.2 What data are we using?
# ==============================================================================

# ==============================================================================
# 1.3 How will we evaluate our model?
# ==============================================================================

# ==============================================================================
# 1.4 Which features of the data will be important to us?
# ==============================================================================

# ==============================================================================
# 1.5 Modelling and 1.6 Experimentation
# ==============================================================================

# ==============================================================================
# 2. Preparing the tools
# ==============================================================================

# Standard libraries
import os                      # files and folders
import re                      # regular expressions (parse messy text like "67 million views")
import time                    # pauses between requests and measuring training time
import json                    # YouTube stores page data as JSON inside the HTML
import random                  # random pause length between requests
import warnings
# joblib worker processes started from a script print this harmless scikit-learn notice hundreds of times
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

# Data analysis and plotting
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Scraping
import requests                # download the HTML of a page
from bs4 import BeautifulSoup  # parse HTML
from urllib import robotparser # read robots.txt rules

# Scikit-Learn: preprocessing and model selection
import sklearn
from sklearn import tree
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import (GroupKFold, KFold, GroupShuffleSplit, GridSearchCV,
                                     cross_validate, learning_curve)

# Scikit-Learn: models
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              GradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Scikit-Learn: evaluation and interpretation
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, precision_recall_curve, roc_curve,
                             silhouette_score)
from sklearn.inspection import permutation_importance

print("pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__)

# ==============================================================================
# 2.1 Settings
# ==============================================================================

# Folders and files
DATA_DIR = "data"
FIG_DIR = "figures"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RAW_FILE = os.path.join(DATA_DIR, "youtube_raw.csv")              # scraped data, saved exactly as collected
PARTIAL_FILE = os.path.join(DATA_DIR, "youtube_raw_partial.csv")  # checkpoint while scraping
CLEAN_FILE = os.path.join(DATA_DIR, "youtube_cleaned.csv")        # data after cleaning
FEATURES_FILE = os.path.join(DATA_DIR, "youtube_features.csv")    # data after feature engineering

# Scraping switch: False = reuse youtube_raw.csv if it exists, True = scrape again (about 1 hour)
FORCE_SCRAPING = False
SCRAPE_DATA = FORCE_SCRAPING or not os.path.exists(RAW_FILE)

FOLLOW_RELATED = True        # also read the "related videos" of every video page (more channels, more variety)
MAX_VIDEOS = 1200            # target number of unique videos
DELAY_RANGE = (2.0, 4.0)     # random pause (seconds) between requests = polite scraping
RESPECT_ROBOTS = True        # skip URLs that robots.txt does not allow

# Extension switch: True = add NEW_VIDEOS videos from new channels to the existing youtube_raw.csv (about 1.5 hours).
# It runs only once: after it finishes, the backup file exists and the notebook reuses the data.
EXTEND_SCRAPING = True
NEW_VIDEOS = 1200            # how many new videos to add
VIDEOS_PER_CHANNEL = 18      # at most this many new videos per channel -> many channels, none dominates
BACKUP_FILE = os.path.join(DATA_DIR, "youtube_raw_first_1200.csv")   # copy of the first 1,200 videos
EXTEND_DATA = EXTEND_SCRAPING and os.path.exists(RAW_FILE) and not os.path.exists(BACKUP_FILE)

if EXTEND_DATA:
    MAX_VIDEOS = NEW_VIDEOS
    FOLLOW_RELATED = False   # related videos mostly bring channels with a single video
    PARTIAL_FILE = os.path.join(DATA_DIR, "youtube_raw_extension_partial.csv")
SCRAPE_DATA = SCRAPE_DATA or EXTEND_DATA
print("Scraping in this run:", SCRAPE_DATA, "| extending the existing data:", EXTEND_DATA)

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# Nicer printing of DataFrames
pd.set_option("display.max_columns", None)
print(pd.set_option("display.width", 200))

SHOW_PLOTS = False   # True = open every figure in a window as well
FIG_COUNTER = [0]

def save_fig(name):
    """Show the current figure and save it as figures/NN_name.png (NN = order in the notebook)."""
    FIG_COUNTER[0] += 1
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{FIG_COUNTER[0]:02d}_{name}.png"), dpi=120)
    if SHOW_PLOTS:
        plt.show()
    plt.close()

# ==============================================================================
# Part I. Data
# ==============================================================================

# ==============================================================================
# 3. Data collection
# ==============================================================================

# ==============================================================================
# 3.1 Data source and scraping rules
# ==============================================================================

# User-Agent: tells the site who is asking (Lecture 2: send a clear User-Agent)
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 UFAR-student-project"),
    "Accept-Language": "en-US,en;q=0.9",    # ask for English text ("views", "ago", ...)
}
COOKIES = {"CONSENT": "YES+cb"}             # skips the cookie-consent page

# Search pages are NOT allowed by robots.txt (we checked), so we use CHANNEL pages instead.
# Add channels of different sizes and topics (big and small, music, sport, tech, education, Armenian ones ...).
# Check each handle in your browser first: https://www.youtube.com/@handle
CHANNEL_HANDLES = [
    "MrBeast", "veritasium", "kurzgesagt", "MKBHD", "LinusTechTips", "NASA", "TED", "3blue1brown", "Vsauce",
    "Fireship", "freecodecamp", "TomScottGo", "MarkRober", "realmadrid", "fcbarcelona", "UEFA", "redbull",
    "NatGeo", "BBCNews", "CNN", "aljazeeraenglish", "buzzfeedtasty", "gordonramsay", "jamieoliver", "EdSheeran",
    "TaylorSwift", "coldplay", "DuaLipa", "PewDiePie", "markiplier", "DudePerfect", "khanacademy", "crashcourse",
    "TEDEd", "Vox", "wired", "Google", "Apple", "Samsung", "TheVerge",
]

# Channels for the extension (section 2.1). All are NEW: none of them is in the first 1,200 videos.
# They add categories that were missing or rare (gaming, comedy, autos, pets, travel, film, howto)
# and more small and Armenian channels. Every handle was checked on 15 December 2026.
NEW_CHANNEL_HANDLES = [
    "jacksepticeye", "JimmyKimmelLive", "TopGear", "bonappetit", "TheDodo", "MarkWiens", "SmarterEveryDay",
    "UnboxTherapy", "Reuters", "NBA", "BillieEilish", "Marvel", "UNICEF", "CivilNetTV",
    "IGN", "LastWeekTonight", "carwow", "BingingWithBabish", "BraveWilderness", "DrewBinsky", "minutephysics",
    "JerryRigEverything", "guardiannews", "NFL", "Adele", "Netflix", "WHO",
    "DanTDM", "TeamCoco", "DougDeMuro", "JoshuaWeissman", "YesTheory", "numberphile", "Mrwhosetheboss",
    "dwnews", "ESPN", "brunomars", "Pixar", "mitocw",
    "GameTheory", "dropout", "CarThrottle", "ThisOldHouse", "Computerphile", "TechLinked", "NBCNews",
    "premierleague", "TheWeeknd", "stanford",
    "CallMeKevin", "ryangeorge", "tested", "TheCodingTrain", "WWE", "sentdex", "statquest", "CGPGrey",
    "penguinz0", "JoeyGraceffa", "NikkieTutorials", "RealEngineering", "Wendoverproductions", "OverSimplified",
    "Kotaku", "SciShow", "pbsspacetime", "AndrejKarpathy", "TwoMinutePapers", "LEMMiNO",
]
# Armenian channels found through related videos in the first scrape (they have no @handle, so we use their id)
NEW_CHANNEL_IDS = ["UCqi9r70a6DuOrXnOra4VLQQ", "UC_yoNMPdmbZFK-ctvNJ_2Kg", "UCuxyLxpTnS6OE7QVe_xsBSw"]

USE_POPULAR_SORT = False     # tested on real YouTube: the "Popular" tab returns the SAME videos as the normal tab -> off

CHANNEL_PAGES = []
for handle in CHANNEL_HANDLES:
    CHANNEL_PAGES.append(f"https://www.youtube.com/@{handle}/videos")
    if USE_POPULAR_SORT:
        CHANNEL_PAGES.append(f"https://www.youtube.com/@{handle}/videos?view=0&sort=p")

if EXTEND_DATA:
    # extension: only the new channels, and remember which videos we already have
    CHANNEL_PAGES = ([f"https://www.youtube.com/@{h}/videos" for h in NEW_CHANNEL_HANDLES]
                     + [f"https://www.youtube.com/channel/{c}/videos" for c in NEW_CHANNEL_IDS])
    EXISTING_IDS = set(pd.read_csv(RAW_FILE)["video_id"])
    print("Videos already in youtube_raw.csv:", len(EXISTING_IDS))
else:
    EXISTING_IDS = set()

SEARCH_QUERIES = []          # disabled (robots.txt). If you ever need them: "https://www.youtube.com/results?search_query=..."
SOURCE_URLS = CHANNEL_PAGES + ["https://www.youtube.com/results?search_query=" + q.replace(" ", "+") for q in SEARCH_QUERIES]
print("Number of source pages:", len(SOURCE_URLS))

robots = robotparser.RobotFileParser()
robots_loaded = False
if RESPECT_ROBOTS:
    try:
        # download robots.txt with the same headers as the scraper and give it to the parser
        robots_text = requests.get("https://www.youtube.com/robots.txt", headers=HEADERS, timeout=30).text
        robots.parse(robots_text.splitlines())
        robots_loaded = True
    except requests.RequestException as e:
        print("Could not download robots.txt (no connection to YouTube from this computer).")

def allowed(url):
    """True if robots.txt allows our bot to open this URL. Without robots.txt we never scrape (see SCRAPE_DATA)."""
    return robots_loaded and robots.can_fetch("*", url)

if robots_loaded:
    print("Channel page allowed:", allowed(SOURCE_URLS[0]))
    print("Search page allowed :", allowed("https://www.youtube.com/results?search_query=test"))
    print("Watch page allowed  :", allowed("https://www.youtube.com/watch?v=dQw4w9WgXcQ"))
else:
    print("The rules can't be checked right now, so no page will be scraped in this run.")

# ==============================================================================
# 3.2 Helper functions for scraping
# ==============================================================================

def polite_sleep():
    # random pause between two requests, so we do not hammer the server
    time.sleep(random.uniform(*DELAY_RANGE))

def get_html(url, retries=3):
    # Download a page and return its HTML text (or None if it failed).
    # Status codes follow the table from Lecture 2.
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=HEADERS, cookies=COOKIES, timeout=30)
        except requests.RequestException as e:
            print("Request error:", e)
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 200:          # success -> parse the body
            response.encoding = "utf-8"          # fix character encoding (Practice 3 hint)
            return response.text
        if response.status_code in (403, 429):   # blocked / too many requests -> wait and retry
            print(f"Status {response.status_code}: slow down, waiting 60 s ...")
            time.sleep(60)
        elif response.status_code == 404:        # not found -> do not retry
            return None
        else:                                    # 5xx server error -> retry with backoff
            time.sleep(5 * (attempt + 1))
    return None

def extract_json_from_html(html, var_name):
    # YouTube puts its data in a <script> tag like:  var ytInitialData = {...};
    # We find that script with BeautifulSoup and read the JSON object after the variable name.
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.find_all("script"):
        text = script.string or script.get_text()
        if text and var_name in text:
            start = text.find("{", text.find(var_name))
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[start:])
                return obj
            except json.JSONDecodeError:
                continue
    return None

def find_all_keys(obj, key):
    # The JSON is deeply nested. This generator walks through it and yields every value stored under `key`.
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from find_all_keys(v, key)
    elif isinstance(obj, list):
        for item in obj:
            yield from find_all_keys(item, key)

def text_of(node):
    # YouTube text is either {"simpleText": "..."} or {"runs": [{"text": "..."}, ...]}
    if node is None:
        return None
    if isinstance(node, str):
        return node
    if "simpleText" in node:
        return node["simpleText"]
    return "".join(run.get("text", "") for run in node.get("runs", []))

def iter_strings(obj):
    # yields every text string found anywhere inside a nested JSON object
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_strings(v)

def parse_video_cards(html, source_url):
    # Read the list of videos from a channel page. YouTube uses different page layouts,
    # so we try several methods ("variants") one after another.
    data = extract_json_from_html(html, "ytInitialData")
    cards = {}
    if data is not None:
        # VARIANT A: old layout: "videoRenderer" / "gridVideoRenderer" objects
        for key in ("videoRenderer", "gridVideoRenderer"):
            for r in find_all_keys(data, key):
                vid = r.get("videoId")
                if vid:
                    cards[vid] = {"video_id": vid, "search_source": source_url,
                                  "card_title": text_of(r.get("title")),
                                  "views_text": text_of(r.get("viewCountText")),
                                  "published_text": text_of(r.get("publishedTimeText")),
                                  "length_text": text_of(r.get("lengthText"))}
        # VARIANT B: new layout: "lockupViewModel" objects (all texts are inside one big object)
        for r in find_all_keys(data, "lockupViewModel"):
            if r.get("contentType") != "LOCKUP_CONTENT_TYPE_VIDEO" or not r.get("contentId"):
                continue
            texts = list(iter_strings(r.get("metadata", {})))
            overlay = list(iter_strings(r.get("contentImage", {})))
            title = next(iter_strings(r.get("metadata", {}).get("lockupMetadataViewModel", {}).get("title", {})), None)
            cards[r["contentId"]] = {
                "video_id": r["contentId"], "search_source": source_url, "card_title": title,
                "views_text": next((t for t in texts if re.search(r"\bviews?\b|watching", t)), None),
                "published_text": next((t for t in texts if t.endswith("ago")), None),
                "length_text": next((t for t in overlay if re.fullmatch(r"\d+(:\d{2})+", t.strip())), None)}
    # VARIANT C (last resort): only video ids, found with a regular expression.
    # The video page gives all the details anyway, so ids are enough.
    if not cards:
        for vid in dict.fromkeys(re.findall(r'"videoId"\s*:\s*"([\w-]{11})"', html)):
            cards[vid] = {"video_id": vid, "search_source": source_url, "card_title": None,
                          "views_text": None, "published_text": None, "length_text": None}
    return list(cards.values())

def find_channel_id(html):
    # the channel id (UC...) is written somewhere in the channel page
    m = re.search(r'"(?:channelId|externalId)":"(UC[\w-]{22})"', html) or re.search(r"channel/(UC[\w-]{22})", html)
    return m.group(1) if m else None

def parse_rss_ids(xml_text):
    # VARIANT D: the public RSS feed of a channel (XML, latest ~15 videos). No API key is needed.
    import warnings
    try:
        from bs4 import XMLParsedAsHTMLWarning          # we read XML with the HTML parser on purpose
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    except ImportError:
        pass
    soup = BeautifulSoup(xml_text, "html.parser")
    return [e.find("yt:videoid").get_text(strip=True) for e in soup.find_all("entry") if e.find("yt:videoid")]

def parse_iso_duration(text):
    # "PT1H2M3S" -> 3723 seconds
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", str(text or ""))
    if not m or not any(m.groups()):
        return None
    h, mi, se = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mi * 60 + se

def scrape_watch_page(video_id):
    # Open the page of ONE video and collect its details.
    # Method 1: the JSON object in the page. Method 2 (fallback): <meta itemprop=...> tags in the HTML head.
    html = get_html(f"https://www.youtube.com/watch?v={video_id}")
    if html is None:
        return None
    player = extract_json_from_html(html, "ytInitialPlayerResponse") or {}   # video details (JSON)
    data = extract_json_from_html(html, "ytInitialData")                     # page content (subscribers, likes)
    details = player.get("videoDetails", {})
    micro = player.get("microformat", {}).get("playerMicroformatRenderer", {})

    soup = BeautifulSoup(html, "html.parser")
    def meta(prop):
        # content of <meta itemprop="prop" content="...">
        tag = soup.find("meta", attrs={"itemprop": prop})
        return tag.get("content") if tag else None

    # subscribers: first look in the JSON, otherwise use a regular expression on the HTML
    subs_text = None
    if data is not None:
        subs_text = next((text_of(x) for x in find_all_keys(data, "subscriberCountText")), None)
    if subs_text is None:
        m = re.search(r"([\d.,]+[KMB]?)\s+subscribers", html)
        subs_text = m.group(0) if m else None

    # likes: often hidden or written differently -> regular expressions, None if not found
    m = re.search(r"like this video along with ([\d,]+) other people", html) or re.search(r'"likeCount":"?(\d+)', html)
    likes_text = m.group(1) if m else None

    row = {
        "video_id": video_id,
        "title": details.get("title") or meta("name"),
        "channel": details.get("author"),
        "channel_id": details.get("channelId") or meta("channelId"),
        "view_count_player": details.get("viewCount") or meta("interactionCount"),
        "length_seconds": details.get("lengthSeconds") or parse_iso_duration(meta("duration")),
        "keywords": "|".join(details.get("keywords", [])),
        "description": details.get("shortDescription"),
        "is_live": details.get("isLiveContent") if details else (meta("isLiveBroadcast") is not None),
        "category": micro.get("category") or meta("genre"),
        "publish_date": micro.get("publishDate") or meta("datePublished") or meta("uploadDate"),
        "is_family_safe": micro.get("isFamilySafe") if micro else meta("isFamilyFriendly"),
        "subscribers_text": subs_text,
        "likes_text": likes_text,
        # ids of the "related videos" shown next to this video (same parser as for channel pages)
        "related_ids": "|".join([c["video_id"] for c in parse_video_cards(html, "") if c["video_id"] != video_id][:20]),
    }
    # channel name and keywords fallbacks from the HTML head
    if not row["channel"]:
        author = soup.find("span", attrs={"itemprop": "author"})
        link = author.find("link", attrs={"itemprop": "name"}) if author else None
        row["channel"] = link.get("content") if link else None
    if not row["keywords"]:
        kw = soup.find("meta", attrs={"name": "keywords"})
        row["keywords"] = "|".join(k.strip() for k in kw.get("content", "").split(",")) if kw else ""
    if not row["description"]:
        d = soup.find("meta", attrs={"name": "description"})
        row["description"] = d.get("content") if d else None
    # if neither method found anything useful, the page was not a real video page
    if row["title"] is None and row["view_count_player"] is None:
        return None
    return row

# ==============================================================================
# 3.3 Collecting the videos from the channel pages
# ==============================================================================

all_cards = []                       # every card we see (duplicates are kept in the raw data)
unique_ids = []                      # unique video ids in the order we found them

if SCRAPE_DATA:
    consecutive_failures = 0
    for url in SOURCE_URLS:
        if len(unique_ids) >= MAX_VIDEOS:
            break
        if RESPECT_ROBOTS and not allowed(url):
            print("Skipped (robots.txt):", url)
            continue
        html = get_html(url)
        polite_sleep()
        if html is None:
            consecutive_failures += 1
            if consecutive_failures >= 5:
                print("Too many failures. We are probably blocked. Stopping.")
                break
            continue
        consecutive_failures = 0
        cards = parse_video_cards(html, url)
        if not cards and "/videos" in url:
            # the page layout was not recognised -> try the channel RSS feed (about 15 latest videos)
            channel_id = find_channel_id(html)
            feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
            if channel_id and allowed(feed_url):          # (the real robots.txt currently disallows the RSS feed)
                feed = get_html(feed_url)
                polite_sleep()
                ids = parse_rss_ids(feed) if feed else []
                cards = [{"video_id": v, "search_source": url, "card_title": None, "views_text": None,
                          "published_text": None, "length_text": None} for v in ids]
                print("  (RSS fallback used)", len(cards), "videos")
        if not cards:
            print("  No videos found on:", url)
        cards = [c for c in cards if c["video_id"] not in EXISTING_IDS][:VIDEOS_PER_CHANNEL]   # only new videos, limited per channel
        for card in cards:
            all_cards.append(card)
            if card["video_id"] not in unique_ids:
                unique_ids.append(card["video_id"])
        print(f"{len(all_cards)} cards, {len(unique_ids)} unique videos")
else:
    print("Raw file exists -> skipping scraping.")

# ==============================================================================
# 3.4 Opening every video page
# ==============================================================================

if SCRAPE_DATA:
    # load the checkpoint if it exists, so we do not scrape the same video twice
    details = {}
    if os.path.exists(PARTIAL_FILE):
        old = pd.read_csv(PARTIAL_FILE)
        details = {row["video_id"]: row for row in old.to_dict("records")}
        print("Resuming. Already scraped:", len(details))

    def add_related(video_id, row):
        # SNOWBALL: add the related videos of this video to the list of videos to scrape
        if not FOLLOW_RELATED:
            return
        related = row.get("related_ids")
        if not isinstance(related, str):
            return
        for rid in related.split("|"):
            if rid and rid not in unique_ids and len(unique_ids) < int(MAX_VIDEOS * 1.2):
                unique_ids.append(rid)
                all_cards.append({"video_id": rid, "search_source": f"related:{video_id}", "card_title": None,
                                  "views_text": None, "published_text": None, "length_text": None})

    consecutive_failures = 0
    i = 0
    while i < len(unique_ids) and len(details) < MAX_VIDEOS:      # the list can grow while we go (snowball)
        video_id = unique_ids[i]
        i += 1
        if video_id in details:                                    # already scraped before (checkpoint)
            add_related(video_id, details[video_id])
            continue
        row = scrape_watch_page(video_id)
        polite_sleep()
        if row is None:
            consecutive_failures += 1
            if consecutive_failures >= 10:
                print("Too many failures. Stopping.")
                break
            continue
        consecutive_failures = 0
        details[video_id] = row
        add_related(video_id, row)
        if len(details) % 50 == 0:                                 # checkpoint
            pd.DataFrame(list(details.values())).to_csv(PARTIAL_FILE, index=False)
            print(f"{len(details)} video pages scraped, {len(unique_ids)} videos in the list")

# ==============================================================================
# 3.5 Saving the raw data
# ==============================================================================

if SCRAPE_DATA and EXTEND_DATA and not details:
    print("No new videos were scraped (no connection or blocked). youtube_raw.csv was not changed.")
elif SCRAPE_DATA:
    # videos loaded from the checkpoint file may have no card in this run -> make a simple card for them
    known_ids = {c["video_id"] for c in all_cards}
    for vid in details:
        if vid not in known_ids:
            all_cards.append({"video_id": vid, "search_source": "checkpoint", "card_title": None,
                              "views_text": None, "published_text": None, "length_text": None})
    cards_df = pd.DataFrame(all_cards)                       # one row per card (with duplicates)
    details_df = pd.DataFrame(list(details.values()))        # one row per video page
    # join by video_id; "inner" keeps only videos whose page was really scraped
    raw = cards_df.merge(details_df, on="video_id", how="inner")
    raw["scraped_at"] = pd.Timestamp.now().strftime("%Y-%m-%d")   # needed later to compute video age
    if EXTEND_DATA:
        old_raw = pd.read_csv(RAW_FILE)
        old_raw.to_csv(BACKUP_FILE, index=False)                 # keep the first 1,200 videos untouched
        raw = pd.concat([old_raw, raw], ignore_index=True).drop_duplicates("video_id", keep="first")
        print("Old videos:", len(old_raw), "| new videos:", len(raw) - len(old_raw))
    raw.to_csv(RAW_FILE, index=False)
    print("Saved", RAW_FILE, "with shape", raw.shape)

# ==============================================================================
# 4. Data understanding
# ==============================================================================

df = pd.read_csv(RAW_FILE)
print("Rows and columns:", df.shape)
print("Unique videos:", df["video_id"].nunique(), "| Channels:", df["channel_id"].nunique())
print(df.head())

df.info()

numerical_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = df.select_dtypes(exclude="number").columns.tolist()
print("Numerical columns:", numerical_columns)
print("Categorical (text, date, boolean) columns:", categorical_columns)
print(df.describe())

print("Videos per category:")
print(df["category"].value_counts())

missing = df.isna().sum()
print("\nMissing values (count and %):")
print(pd.DataFrame({"missing": missing, "percent": (missing / len(df) * 100).round(2)})[missing > 0])

print("\nExamples of raw text values:")
print(df[["views_text", "published_text", "length_text", "subscribers_text", "likes_text"]].sample(5, random_state=RANDOM_STATE))

# ==============================================================================
# 5. Data cleaning
# ==============================================================================

# ==============================================================================
# 5.1 Duplicates
# ==============================================================================

print("Duplicated rows:", df.duplicated().sum())
print("Duplicated video_id:", df.duplicated(subset="video_id").sum())

df = df.drop_duplicates(subset="video_id").reset_index(drop=True)
print("Rows after removing duplicates:", len(df))

# ==============================================================================
# 5.2 Wrong data types and inconsistent formats
# ==============================================================================

def parse_count(text):
    #"67 million views" -> 67000000 | "1.2K" -> 1200 | "12,345" -> 12345 | "No views" -> 0 | missing -> NaN
    if pd.isna(text):
        return np.nan
    t = str(text).lower().replace(",", "").strip()
    if t.startswith("no "):
        return 0.0
    match = re.search(r"(\d+(?:\.\d+)?)\s*([kmb]?)", t)
    if not match:
        return np.nan
    multiplier = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[match.group(2)]
    return float(match.group(1)) * multiplier

def parse_duration(text):
    #"1:02:03" -> 3723 seconds | "49:40" -> 2980 | missing -> NaN
    if pd.isna(text):
        return np.nan
    parts = str(text).strip().split(":")
    if not all(p.isdigit() for p in parts):
        return np.nan
    seconds = 0
    for p in parts:
        seconds = seconds * 60 + int(p)
    return float(seconds)

def parse_relative_days(text):
    #"3 years ago" or "1d ago" or "2mo ago" -> days (approximate, used only if the exact date is missing)
    if pd.isna(text):
        return np.nan
    match = re.search(r"(\d+)\s*(seconds?|secs?|s|minutes?|mins?|hours?|hrs?|h|days?|d|weeks?|w|months?|mo|years?|yrs?|y)\b",
                      str(text).lower())
    if not match:
        return np.nan
    unit = match.group(2)
    days_per_unit = {"s": 1/86400, "m": 1/1440, "h": 1/24, "d": 1, "w": 7, "mo": 30, "y": 365}
    if unit.startswith("mo"):
        key = "mo"
    else:
        key = unit[0]
    return int(match.group(1)) * days_per_unit[key]

for text in ["67 million views", "1.2K", "12,345 views", "No views", "528M subscribers"]:
    print(f"parse_count({text!r}) = {parse_count(text)}")
for text in ["49:40", "1:02:03"]:
    print(f"parse_duration({text!r}) = {parse_duration(text)}")
for text in ["1d ago", "2mo ago", "3 years ago"]:
    print(f"parse_relative_days({text!r}) = {parse_relative_days(text)}")

# Views: exact number from the video page, otherwise the parsed card text
df["view_count_player"] = pd.to_numeric(df["view_count_player"], errors="coerce")
df["views"] = df["view_count_player"].fillna(df["views_text"].apply(parse_count))
print("Views missing on the video page:", df["view_count_player"].isna().sum())
print("Views still missing after using the card text:", df["views"].isna().sum())

# Duration in seconds: exact value from the page, otherwise the parsed "49:40"
df["length_seconds"] = pd.to_numeric(df["length_seconds"], errors="coerce")
df["duration_sec"] = df["length_seconds"].fillna(df["length_text"].apply(parse_duration))

# Subscribers and likes: text -> number
df["subscribers"] = df["subscribers_text"].apply(parse_count)
df["likes"] = df["likes_text"].apply(parse_count)

# Dates: text -> datetime without time zone
df["publish_date"] = pd.to_datetime(df["publish_date"], format="ISO8601", errors="coerce", utc=True).dt.tz_localize(None)
df["scraped_at"] = pd.to_datetime(df["scraped_at"])

# If the exact date is missing, estimate it from "3 years ago"
approx_days = df["published_text"].apply(parse_relative_days)
print("Dates missing:", df["publish_date"].isna().sum())
df["publish_date"] = df["publish_date"].fillna(df["scraped_at"] - pd.to_timedelta(approx_days, unit="D"))

print("\nData types after the conversion:")
print(df[["views", "duration_sec", "subscribers", "likes", "publish_date", "scraped_at"]].dtypes)

# ==============================================================================
# 5.3 Invalid values
# ==============================================================================

latest_allowed_date = df["scraped_at"] + pd.Timedelta(days=1)
print("Live streams:", df["is_live"].sum())
print("Duration <= 0 or missing:", (df["duration_sec"].fillna(0) <= 0).sum())
print("Views negative or missing:", (~(df["views"] >= 0)).sum())
print("Publish date in the future:", (df["publish_date"] > latest_allowed_date).sum())

valid = (~df["is_live"]) & (df["duration_sec"] > 0) & (df["views"] >= 0) & (df["publish_date"] <= latest_allowed_date)
df = df[valid].reset_index(drop=True)
print("\nRows after removing invalid values:", len(df))

# ==============================================================================
# 5.4 Inconsistent categories and missing values
# ==============================================================================

print("Unique categories:", sorted(df["category"].dropna().unique()))
print("Channel ids with more than one name:", (df.groupby("channel_id")["channel"].nunique() > 1).sum())
print("Values of is_family_safe:", df["is_family_safe"].unique())

missing = df.isna().sum()
print("\nMissing values after the conversion (count and %):")
print(pd.DataFrame({"missing": missing, "percent": (missing / len(df) * 100).round(2)})[missing > 0])

# Flag columns: 1 = the value was missing, 0 = present
df["subscribers_missing"] = np.where(df["subscribers"].isna(), 1, 0)
df["likes_missing"] = np.where(df["likes"].isna(), 1, 0)

# Text columns: an empty value is a valid value
df["description"] = df["description"].fillna("")
df["keywords"] = df["keywords"].fillna("")
df["title"] = df["title"].fillna(df["card_title"])
df["category"] = df["category"].fillna("Unknown")

print("Subscribers missing:", df["subscribers"].isna().sum(), "| Likes missing:", df["likes"].isna().sum())

# ==============================================================================
# 5.5 Outliers
# ==============================================================================

def iqr_outliers(series):
    """Return the lower bound, the upper bound and a boolean mask of IQR outliers."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return lower, upper, (series < lower) | (series > upper)

df["log_views"] = np.log1p(df["views"])
lower, upper, views_outliers = iqr_outliers(df["log_views"])
print(f"log_views bounds: {lower:.2f} to {upper:.2f}")
print("Views outliers:", views_outliers.sum())
print(df.loc[views_outliers, ["title", "channel", "views"]])

log_dur = np.log1p(df["duration_sec"] / 60)
lower_d, upper_d, dur_outliers = iqr_outliers(log_dur)
print(f"\nDuration bounds in minutes: {np.expm1(lower_d):.1f} to {np.expm1(upper_d):.1f}")
print("Duration outliers:", dur_outliers.sum(), f"({dur_outliers.mean() * 100:.1f}% of the data)")
print(df.nlargest(5, "duration_sec")[["title", "channel", "duration_sec"]])

# ==============================================================================
# 5.6 Tidying up and saving the cleaned data
# ==============================================================================

drop_cols = ["card_title", "views_text", "published_text", "length_text", "subscribers_text", "likes_text",
             "comments_text", "related_ids", "length_seconds", "view_count_player", "search_source", "is_live",
             "is_family_safe"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
df = df.sort_values("publish_date").reset_index(drop=True)
df.to_csv(CLEAN_FILE, index=False)
print("Saved", CLEAN_FILE, "with shape", df.shape)
print(df.head())

# ==============================================================================
# 6. Feature engineering
# ==============================================================================

# Time features
df["age_days"] = (df["scraped_at"] - df["publish_date"]).dt.days.clip(lower=1)   # at least 1 day
df["publish_weekday"] = df["publish_date"].dt.day_of_week                           # 0 = Monday ... 6 = Sunday
df["publish_month"] = df["publish_date"].dt.month
df["publish_year"] = df["publish_date"].dt.year

# Title features
df["title_length"] = df["title"].str.len()
df["title_word_count"] = df["title"].str.split().str.len()
df["title_upper_ratio"] = df["title"].apply(lambda t: sum(ch.isupper() for ch in t) / max(1, sum(ch.isalpha() for ch in t)))
df["title_has_number"] = df["title"].str.contains(r"\d").astype(int)
df["title_has_question"] = df["title"].str.contains("?", regex=False).astype(int)
df["title_has_exclaim"] = df["title"].str.contains("!", regex=False).astype(int)

# Tags and description features
df["n_tags"] = df["keywords"].apply(lambda s: 0 if s == "" else len(s.split("|")))
df["description_length"] = df["description"].str.len()
df["n_hashtags"] = (df["title"] + " " + df["description"]).str.count("#")

# Duration and log transforms of skewed columns
df["duration_min"] = df["duration_sec"] / 60
df["log_duration"] = np.log1p(df["duration_min"])
df["log_age_days"] = np.log1p(df["age_days"])
df["log_subscribers"] = np.log1p(df["subscribers"])      # stays NaN where subscribers are missing

# Popularity without the age effect: views per day
df["views_per_day"] = df["views"] / df["age_days"]
df["log_views_per_day"] = np.log1p(df["views_per_day"])

df.to_csv(FEATURES_FILE, index=False)
print("Shape after feature engineering:", df.shape)
print(df[["title", "title_length", "title_word_count", "title_upper_ratio", "n_tags", "age_days", "log_views"]].head())

# ==============================================================================
# 6.1 Feature dictionary
# ==============================================================================

# ==============================================================================
# 7. Exploratory data analysis (EDA)
# ==============================================================================

# ==============================================================================
# 7.1 Univariate analysis (one variable at a time)
# ==============================================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["views"], bins=50)
axes[0].set(title="Views (raw): very skewed", xlabel="Views", ylabel="Number of videos")
axes[1].hist(df["log_views"], bins=40)
axes[1].set(title="log(1 + views): much closer to normal", xlabel="log views", ylabel="Number of videos")
save_fig("views_distribution")

fig, ax = plt.subplots(figsize=(8, 3))
ax.boxplot(df["log_views"], orientation="horizontal")
ax.set(title="Box plot of log views", xlabel="log views")
save_fig("views_boxplot")

fig, ax = plt.subplots(figsize=(9, 4))
df["category"].value_counts().plot(kind="bar", ax=ax)
ax.set(title="Videos per category", ylabel="Number of videos")
save_fig("category_counts")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df["duration_min"][df["duration_min"] < df["duration_min"].quantile(0.99)], bins=40)
ax.set(title="Video duration (top 1% cut)", xlabel="Minutes", ylabel="Number of videos")
save_fig("duration_distribution")

# ==============================================================================
# 7.2 Bivariate analysis (two variables)
# ==============================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for ax, col, title in zip(axes, ["log_duration", "log_subscribers", "log_age_days"],
                          ["Duration vs views", "Channel subscribers vs views", "Video age vs views"]):
    ax.scatter(df[col], df["log_views"], alpha=0.4)
    ax.set(title=title, xlabel=col)
axes[0].set_ylabel("log views")
save_fig("scatter_plots")

# ==============================================================================
# 7.3 Group-based analysis
# ==============================================================================

category_stats = df.groupby("category")["log_views"].agg(["count", "mean", "median"]).sort_values("mean", ascending=False)
print(category_stats.round(2))

fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=df, x="category", y="log_views", order=category_stats.index, ax=ax)
ax.set(title="log views by category", xlabel="")
ax.tick_params(axis="x", rotation=45)
save_fig("views_by_category")

weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(figsize=(8, 4))
weekday_means = df.groupby("publish_weekday")["log_views_per_day"].mean()
print("\nMean log views per day by weekday:", weekday_means.round(2).tolist())
weekday_means.plot(kind="bar", ax=ax)
ax.set(title="Average log views per day by weekday of publishing", xlabel="", ylabel="log views per day")
ax.set_xticklabels(weekday_names, rotation=0)
save_fig("views_by_weekday")

# ==============================================================================
# 7.4 Channel analysis
# ==============================================================================

videos_per_channel = df["channel"].value_counts()
print("Channels:", len(videos_per_channel))
print("Videos per channel: median", int(videos_per_channel.median()), "| max", videos_per_channel.max())
print("Channels with only 1 video:", (videos_per_channel == 1).sum())
print("Distinct subscriber values:", df["subscribers"].nunique())
print("Channels per category:", df.groupby("category")["channel_id"].nunique().to_dict())

# eta squared: share of the variation of log_views explained by the channel
total_ss = ((df["log_views"] - df["log_views"].mean()) ** 2).sum()
within_ss = ((df["log_views"] - df.groupby("channel")["log_views"].transform("mean")) ** 2).sum()
print(f"Share of the variation of log_views explained by the channel (eta squared): {1 - within_ss / total_ss:.3f}")

top_channels = videos_per_channel.index[:20]
order = df[df["channel"].isin(top_channels)].groupby("channel")["log_views"].median().sort_values().index
fig, ax = plt.subplots(figsize=(10, 7))
sns.boxplot(data=df[df["channel"].isin(top_channels)], y="channel", x="log_views", order=order, ax=ax)
ax.set(title="log views of the 20 largest channels in the data", ylabel="", xlabel="log views")
save_fig("views_by_channel")

# ==============================================================================
# 7.5 Trend analysis (time)
# ==============================================================================

yearly = df.groupby("publish_year").agg(videos=("video_id", "count"), median_views=("views", "median"))
print(yearly)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(yearly.index, yearly["videos"], marker="o")
axes[0].set(title="Videos in the dataset per publish year", xlabel="Year", ylabel="Videos")
axes[1].plot(yearly.index, yearly["median_views"], marker="o")
axes[1].set(title="Median views per publish year", xlabel="Year", ylabel="Median views")
save_fig("trend_by_year")

print("Correlation between publish_month and log_age_days:", round(df["publish_month"].corr(df["log_age_days"]), 3))

# ==============================================================================
# 7.6 Multivariate analysis and correlation
# ==============================================================================

corr_cols = ["log_views", "log_views_per_day", "log_duration", "log_age_days", "log_subscribers", "title_length",
             "title_word_count", "title_upper_ratio", "n_tags", "description_length", "n_hashtags", "publish_month", "likes"]
corr_matrix = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5, vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation matrix")
save_fig("correlation_heatmap")

pair_cols = ["log_views", "log_duration", "log_subscribers", "log_age_days", "title_length"]
sns.pairplot(df[pair_cols].sample(300, random_state=RANDOM_STATE), plot_kws={"alpha": 0.5})
save_fig("pairplot")

# ==============================================================================
# 7.7 Analytical findings
# ==============================================================================

corr_with_views = corr_matrix["log_views"].drop(["log_views", "log_views_per_day"]).sort_values(ascending=False)
print("Correlation with log_views:")
print(corr_with_views.round(3))

print("\nMedian views:", int(df["views"].median()), "| Mean views:", int(df["views"].mean()))
top10 = df.nlargest(int(0.1 * len(df)), "views")
print("Top 10% of videos get", round(top10["views"].sum() / df["views"].sum() * 100, 1), "% of all views")
print("Share of videos published in the last year:", round((df["age_days"] <= 365).mean() * 100, 1), "%")

# ==============================================================================
# Part II. Machine learning
# ==============================================================================

# ==============================================================================
# 8. Problem definition
# ==============================================================================

# ==============================================================================
# 8.1 Choosing the metrics
# ==============================================================================

# ==============================================================================
# 8.2 Evaluation strategy
# ==============================================================================

# ==============================================================================
# 9. Preparing the data for modelling
# ==============================================================================

NUMERIC_FEATURES = ["log_duration", "log_age_days", "log_subscribers", "title_length", "title_word_count",
                    "title_upper_ratio", "title_has_number", "title_has_question", "title_has_exclaim",
                    "n_tags", "description_length", "n_hashtags", "publish_weekday", "publish_month"]
CATEGORICAL_FEATURES = ["category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = df[FEATURES]
y_reg = df["log_views"]
groups = df["channel_id"]
print("Number of features:", len(FEATURES), "| Number of videos:", len(X), "| Number of channels:", groups.nunique())
print(X.head())

# ==============================================================================
# 9.1 Creating the training, validation and test sets (by channel)
# ==============================================================================

outer_split = GroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
dev_idx, test_idx = next(outer_split.split(X, y_reg, groups))

inner_split = GroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
train_rel, val_rel = next(inner_split.split(dev_idx, groups=groups.iloc[dev_idx]))
train_idx, val_idx = dev_idx[train_rel], dev_idx[val_rel]

df["split"] = "train"
df.loc[val_idx, "split"] = "validation"
df.loc[test_idx, "split"] = "test"
print(df.groupby("split").agg(videos=("video_id", "count"), channels=("channel_id", "nunique"))
        .reindex(["train", "validation", "test"]))

# No channel may appear in two sets
train_ch, val_ch, test_ch = (set(groups.iloc[i]) for i in (train_idx, val_idx, test_idx))
print("\nChannels shared between sets:", len(train_ch & val_ch) + len(train_ch & test_ch) + len(val_ch & test_ch))
print("Test channels:", sorted(df.loc[test_idx, "channel"].unique()))

# ==============================================================================
# 9.2 Defining the classification label from the training set
# ==============================================================================

POPULAR_THRESHOLD = df.loc[train_idx, "views_per_day"].quantile(0.80)
df["popular"] = (df["views_per_day"] >= POPULAR_THRESHOLD).astype(int)
y_clf = df["popular"]

print(f"Popular threshold (views per day, from the training set): {POPULAR_THRESHOLD:,.0f}")
print("Share of popular videos per set:")
print(df.groupby("split")["popular"].mean().reindex(["train", "validation", "test"]).round(3))

X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
y_train, y_val, y_test = y_reg.iloc[train_idx], y_reg.iloc[val_idx], y_reg.iloc[test_idx]
c_train, c_val, c_test = y_clf.iloc[train_idx], y_clf.iloc[val_idx], y_clf.iloc[test_idx]
g_train = groups.iloc[train_idx]

# Training + validation together ("development set") for the final model
dev_idx = np.concatenate([train_idx, val_idx])
X_dev, y_dev, c_dev, g_dev = X.iloc[dev_idx], y_reg.iloc[dev_idx], y_clf.iloc[dev_idx], groups.iloc[dev_idx]

id_cols = ["video_id", "title", "channel", "channel_id"]
for name, idx in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
    df.iloc[idx][id_cols + FEATURES + ["log_views", "popular"]].to_csv(
        os.path.join(DATA_DIR, f"youtube_{name}.csv"), index=False)
print("Train:", len(X_train), "| Validation:", len(X_val), "| Test:", len(X_test))

# ==============================================================================
# 9.3 Preprocessing inside a pipeline
# ==============================================================================

def make_pipeline_for(model, scale=True):
    """Imputation (+ scaling) for numeric columns, one-hot encoding for category, then the model."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    preprocessor = ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
         CATEGORICAL_FEATURES)])
    return Pipeline([("prep", preprocessor), ("model", model)])

# Example: what does the preprocessor produce?
example = make_pipeline_for(LinearRegression()).fit(X_train, y_train)
print("Columns after preprocessing:", list(example.named_steps["prep"].get_feature_names_out()))

# ==============================================================================
# 9.4 Cross-validation that respects channels
# ==============================================================================

group_cv = GroupKFold(n_splits=5)
random_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ==============================================================================
# 10. Task 1: Regression (predicting log views)
# ==============================================================================

# ==============================================================================
# 10.1 Evaluation function
# ==============================================================================

def regression_scores(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse), "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_true, y_pred))}

# ==============================================================================
# 10.2 Tuning and evaluating every model with one function
# ==============================================================================

reg_results, reg_models, reg_params = {}, {}, {}

def tune_regressor(name, model, param_grid=None, scale=True):
    pipe = make_pipeline_for(model, scale=scale)
    start = time.time()
    if param_grid:
        search = GridSearchCV(pipe, param_grid, scoring="neg_root_mean_squared_error", cv=group_cv, n_jobs=-1)
        search.fit(X_train, y_train, groups=g_train)
        pipe, params = search.best_estimator_, search.best_params_
    else:
        pipe.fit(X_train, y_train)
        params = {}
    fit_time = time.time() - start

    grouped = cross_validate(pipe, X_train, y_train, groups=g_train, cv=group_cv,
                             scoring=["r2", "neg_root_mean_squared_error"], n_jobs=-1)
    random_r2 = cross_validate(pipe, X_train, y_train, cv=random_cv, scoring="r2", n_jobs=-1)["test_score"]
    val = regression_scores(y_val, pipe.predict(X_val))
    reg_results[name] = {"Train R2": r2_score(y_train, pipe.predict(X_train)),
                         "CV R2 (channel)": grouped["test_r2"].mean(), "CV R2 std": grouped["test_r2"].std(),
                         "CV RMSE (channel)": -grouped["test_neg_root_mean_squared_error"].mean(),
                         "CV R2 (random)": random_r2.mean(),
                         "Val MAE": val["MAE"], "Val RMSE": val["RMSE"], "Val R2": val["R2"],
                         "Time (s)": fit_time}
    reg_models[name], reg_params[name] = pipe, params
    r = reg_results[name]
    print(f"{name}: best params {params}")
    print(f"  CV R2 (channel) = {r['CV R2 (channel)']:.3f} ± {r['CV R2 std']:.3f} | CV R2 (random) = {r['CV R2 (random)']:.3f}"
          f" | Val RMSE = {r['Val RMSE']:.3f} | Val R2 = {r['Val R2']:.3f}")
    return pipe

# ==============================================================================
# 10.3 The baseline
# ==============================================================================

tune_regressor("Baseline (mean)", DummyRegressor(strategy="mean"))

# ==============================================================================
# 10.4 Linear models: Linear Regression, Ridge and Lasso
# ==============================================================================

tune_regressor("Linear Regression", LinearRegression())
tune_regressor("Ridge", Ridge(), {"model__alpha": [0.1, 1, 10, 100, 300, 1000, 3000, 10000]})
lasso_pipe = tune_regressor("Lasso", Lasso(max_iter=50000), {"model__alpha": [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1]})

lasso_coefs = pd.Series(lasso_pipe.named_steps["model"].coef_, index=lasso_pipe.named_steps["prep"].get_feature_names_out())
print("\nFeatures removed by Lasso (coefficient = 0):", list(lasso_coefs[lasso_coefs == 0].index))

# ==============================================================================
# 10.5 Decision Tree
# ==============================================================================

tune_regressor("Decision Tree", tree.DecisionTreeRegressor(random_state=RANDOM_STATE),
               {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None], "model__min_samples_leaf": [1, 5, 10, 20, 40]},
               scale=False)

# ==============================================================================
# 10.6 K-Nearest Neighbours (KNN)
# ==============================================================================

tune_regressor("KNN", KNeighborsRegressor(),
               {"model__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51], "model__weights": ["uniform", "distance"]})

# ==============================================================================
# 10.7 Support Vector Regression (SVR)
# ==============================================================================

tune_regressor("SVR", SVR(kernel="rbf"),
               {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.1], "model__epsilon": [0.1, 0.5]})

# ==============================================================================
# 10.8 Ensembles: Random Forest and Gradient Boosting
# ==============================================================================

tune_regressor("Random Forest", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
               {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5, 10], "model__max_features": [0.33, 0.66, 1.0]},
               scale=False)
tune_regressor("Gradient Boosting", GradientBoostingRegressor(random_state=RANDOM_STATE),
               {"model__n_estimators": [100, 300], "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3, 4], "model__subsample": [0.8]},
               scale=False)

# ==============================================================================
# 10.9 Comparing the regression models
# ==============================================================================

reg_table = pd.DataFrame(reg_results).T
reg_table.to_csv(os.path.join(DATA_DIR, "regression_results.csv"))
print(reg_table.round(3))

order = reg_table.drop("Baseline (mean)").sort_values("CV RMSE (channel)").index
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
reg_table.loc[order, ["CV R2 (random)", "CV R2 (channel)", "Val R2"]].plot(kind="bar", ax=axes[0])
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set(title="R²: random split vs new channels", ylabel="R²")
axes[0].tick_params(axis="x", rotation=40)
reg_table.loc[order, "CV RMSE (channel)"].plot(kind="bar", ax=axes[1], color="tab:orange",
                                               yerr=None)
axes[1].axhline(reg_table.loc["Baseline (mean)", "CV RMSE (channel)"], color="black", ls="--", label="Baseline")
axes[1].set(title="Cross-validated RMSE on new channels (lower is better)", ylabel="RMSE (log views)")
axes[1].legend()
axes[1].tick_params(axis="x", rotation=40)
save_fig("regression_comparison")

# ==============================================================================
# 10.10 Seeing overfitting
# ==============================================================================

depths = range(1, 16)
train_scores, val_scores = [], []
for d in depths:
    pipe_depth = make_pipeline_for(tree.DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE), scale=False)
    pipe_depth.fit(X_train, y_train)
    train_scores.append(pipe_depth.score(X_train, y_train))
    val_scores.append(pipe_depth.score(X_val, y_val))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(depths, train_scores, marker="o", label="Train R²")
ax.plot(depths, val_scores, marker="o", label="Validation R² (new channels)")
ax.set(xlabel="max_depth of the tree", ylabel="R²", title="Overfitting: the train score keeps growing, the validation score doesn't")
ax.legend()
ax.grid(True)
save_fig("tree_overfitting")
print(pd.DataFrame({"depth": list(depths), "train R2": train_scores, "validation R2": val_scores}).round(3).to_string(index=False))

# ==============================================================================
# 11. Task 2: Classification (popular or not)
# ==============================================================================

# ==============================================================================
# 11.1 Evaluation function
# ==============================================================================

def classification_scores(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "F1": f1_score(y_true, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_true, proba),
            "PR-AUC": average_precision_score(y_true, proba)}

# ==============================================================================
# 11.2 Tuning and evaluating every classifier with one function
# ==============================================================================

clf_results, clf_models, clf_params = {}, {}, {}

def tune_classifier(name, model, param_grid=None, scale=True):
    pipe = make_pipeline_for(model, scale=scale)
    start = time.time()
    if param_grid:
        search = GridSearchCV(pipe, param_grid, scoring="average_precision", cv=group_cv, n_jobs=-1)
        search.fit(X_train, c_train, groups=g_train)
        pipe, params = search.best_estimator_, search.best_params_
    else:
        pipe.fit(X_train, c_train)
        params = {}
    fit_time = time.time() - start

    grouped = cross_validate(pipe, X_train, c_train, groups=g_train, cv=group_cv,
                             scoring=["average_precision", "f1"], n_jobs=-1)
    random_ap = cross_validate(pipe, X_train, c_train, cv=random_cv, scoring="average_precision", n_jobs=-1)["test_score"]
    val = classification_scores(c_val, pipe.predict_proba(X_val)[:, 1])
    clf_results[name] = {"CV PR-AUC (channel)": grouped["test_average_precision"].mean(),
                         "CV PR-AUC std": grouped["test_average_precision"].std(),
                         "CV F1 (channel)": grouped["test_f1"].mean(),
                         "CV PR-AUC (random)": random_ap.mean(),
                         **{f"Val {k}": v for k, v in val.items()},
                         "Time (s)": fit_time}
    clf_models[name], clf_params[name] = pipe, params
    r = clf_results[name]
    print(f"{name}: best params {params}")
    print(f"  CV PR-AUC (channel) = {r['CV PR-AUC (channel)']:.3f} ± {r['CV PR-AUC std']:.3f} | CV PR-AUC (random) = "
          f"{r['CV PR-AUC (random)']:.3f} | Val F1 = {r['Val F1']:.3f} | Val ROC-AUC = {r['Val ROC-AUC']:.3f}")
    return pipe

# ==============================================================================
# 11.3 The baseline
# ==============================================================================

tune_classifier("Baseline (always not popular)", DummyClassifier(strategy="most_frequent"))

# ==============================================================================
# 11.4 Logistic Regression
# ==============================================================================

tune_classifier("Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=5000),
                {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]})

# ==============================================================================
# 11.5 Decision Tree, KNN and Naive Bayes
# ==============================================================================

tune_classifier("Decision Tree", tree.DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, 12], "model__min_samples_leaf": [1, 5, 10, 20, 40]},
                scale=False)
tune_classifier("KNN", KNeighborsClassifier(),
                {"model__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51], "model__weights": ["uniform", "distance"]})
tune_classifier("Naive Bayes", GaussianNB())

# ==============================================================================
# 11.6 Support Vector Classifier, Random Forest and Gradient Boosting
# ==============================================================================

tune_classifier("SVC", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
                                             ensemble=False),
                {"model__estimator__C": [0.1, 1, 10, 100], "model__estimator__gamma": ["scale", 0.01, 0.1]})
tune_classifier("Random Forest", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                        random_state=RANDOM_STATE, n_jobs=-1),
                {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 5, 10], "model__max_features": [0.33, 0.66, 1.0]},
                scale=False)
tune_classifier("Gradient Boosting", GradientBoostingClassifier(random_state=RANDOM_STATE),
                {"model__n_estimators": [100, 300], "model__learning_rate": [0.03, 0.1],
                 "model__max_depth": [2, 3, 4], "model__subsample": [0.8]},
                scale=False)

# ==============================================================================
# 11.7 Comparing the classifiers
# ==============================================================================

clf_table = pd.DataFrame(clf_results).T
clf_table.to_csv(os.path.join(DATA_DIR, "classification_results.csv"))
print(clf_table.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for name, model in clf_models.items():
    if name.startswith("Baseline"):
        continue
    proba = model.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(c_val, proba)
    prec, rec, _ = precision_recall_curve(c_val, proba)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(c_val, proba):.2f})")
    axes[1].plot(rec, prec, label=f"{name} ({average_precision_score(c_val, proba):.2f})")
axes[0].plot([0, 1], [0, 1], "k--", label="Random guess")
axes[0].set(title="ROC curves (validation)", xlabel="False positive rate", ylabel="True positive rate (recall)")
axes[1].axhline(c_val.mean(), color="black", ls="--", label="Random guess")
axes[1].set(title="Precision-recall curves (validation)", xlabel="Recall", ylabel="Precision")
axes[0].legend(fontsize=8)
axes[1].legend(fontsize=8)
save_fig("classifier_roc_pr_curves")

# ==============================================================================
# 12. Choosing the best models
# ==============================================================================

# ==============================================================================
# 12.1 Advantages and limitations of the models
# ==============================================================================

# ==============================================================================
# 12.2 The selection rule
# ==============================================================================

reg_rank = pd.DataFrame({
    "CV RMSE (channel)": reg_table["CV RMSE (channel)"].rank(),
    "CV R2 (channel)": reg_table["CV R2 (channel)"].rank(ascending=False),
    "Val RMSE": reg_table["Val RMSE"].rank(),
    "Val R2": reg_table["Val R2"].rank(ascending=False)}).drop("Baseline (mean)")
reg_rank["Mean rank"] = reg_rank.mean(axis=1)
print("Regression models ranked (1 = best):")
print(reg_rank.sort_values("Mean rank"))

clf_rank = pd.DataFrame({
    "CV PR-AUC (channel)": clf_table["CV PR-AUC (channel)"].rank(ascending=False),
    "Val PR-AUC": clf_table["Val PR-AUC"].rank(ascending=False),
    "Val ROC-AUC": clf_table["Val ROC-AUC"].rank(ascending=False),
    "Val F1": clf_table["Val F1"].rank(ascending=False)}).drop("Baseline (always not popular)")
clf_rank["Mean rank"] = clf_rank.mean(axis=1)
print("\nClassifiers ranked (1 = best):")
print(clf_rank.sort_values("Mean rank"))

# The model with the best mean rank over the four criteria
BEST_REG_NAME = reg_rank["Mean rank"].idxmin()
BEST_CLF_NAME = clf_rank["Mean rank"].idxmin()
print("Chosen regression model:", BEST_REG_NAME, reg_params[BEST_REG_NAME])
print("Chosen classifier:", BEST_CLF_NAME, clf_params[BEST_CLF_NAME])

# ==============================================================================
# 12.3 Learning curve of the chosen regression model
# ==============================================================================

sizes, lc_train, lc_val = learning_curve(clone(reg_models[BEST_REG_NAME]), X_dev, y_dev, groups=g_dev, cv=group_cv,
                                         train_sizes=np.linspace(0.2, 1.0, 6), scoring="r2", n_jobs=-1)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(sizes, lc_train.mean(axis=1), marker="o", label="Training R²")
ax.plot(sizes, lc_val.mean(axis=1), marker="o", label="Cross-validated R² (new channels)")
ax.fill_between(sizes, lc_val.mean(axis=1) - lc_val.std(axis=1), lc_val.mean(axis=1) + lc_val.std(axis=1), alpha=0.2)
ax.set(title=f"Learning curve: {BEST_REG_NAME}", xlabel="Number of training videos", ylabel="R²")
ax.legend()
ax.grid(True)
save_fig("learning_curve")
print(pd.DataFrame({"training videos": sizes, "train R2": lc_train.mean(axis=1), "CV R2": lc_val.mean(axis=1),
                    "CV R2 std": lc_val.std(axis=1)}).round(3).to_string(index=False))

# ==============================================================================
# 12.4 Choosing the decision threshold of the classifier
# ==============================================================================

val_proba = clf_models[BEST_CLF_NAME].predict_proba(X_val)[:, 1]
thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
f1_by_threshold = [f1_score(c_val, (val_proba >= t).astype(int), zero_division=0) for t in thresholds]
BEST_THRESHOLD = float(thresholds[int(np.argmax(f1_by_threshold))])

print(f"Best threshold on validation: {BEST_THRESHOLD:.2f} (F1 = {max(f1_by_threshold):.3f})")
print(f"F1 at the default threshold 0.50: {f1_score(c_val, (val_proba >= 0.5).astype(int)):.3f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(thresholds, f1_by_threshold)
ax.axvline(BEST_THRESHOLD, color="red", ls="--", label=f"Chosen threshold = {BEST_THRESHOLD:.2f}")
ax.axvline(0.5, color="grey", ls=":", label="Default 0.5")
ax.set(title=f"Validation F1 for different thresholds ({BEST_CLF_NAME})", xlabel="Threshold", ylabel="F1")
ax.legend()
save_fig("threshold_tuning")

# ==============================================================================
# 13. The final test
# ==============================================================================

final_reg = clone(reg_models[BEST_REG_NAME]).fit(X_dev, y_dev)
final_clf = clone(clf_models[BEST_CLF_NAME]).fit(X_dev, c_dev)
baseline_reg = make_pipeline_for(DummyRegressor()).fit(X_dev, y_dev)

y_pred_test = final_reg.predict(X_test)
test_reg = regression_scores(y_test, y_pred_test)
test_base = regression_scores(y_test, baseline_reg.predict(X_test))
print(f"REGRESSION ({BEST_REG_NAME}) on the test channels:")
print("  model   :", {k: round(v, 3) for k, v in test_reg.items()})
print("  baseline:", {k: round(v, 3) for k, v in test_base.items()})

c_proba_test = final_clf.predict_proba(X_test)[:, 1]
c_pred_test = (c_proba_test >= BEST_THRESHOLD).astype(int)
test_clf = classification_scores(c_test, c_proba_test, BEST_THRESHOLD)
test_clf_default = classification_scores(c_test, c_proba_test, 0.5)
print(f"\nCLASSIFICATION ({BEST_CLF_NAME}) on the test channels:")
print(f"  threshold {BEST_THRESHOLD:.2f}:", {k: round(v, 3) for k, v in test_clf.items()})
print("  threshold 0.50:", {k: round(v, 3) for k, v in test_clf_default.items()})
print("\nClassification report (chosen threshold):")
print(classification_report(c_test, c_pred_test, target_names=["not popular", "popular"]))

# ==============================================================================
# 13.1 Confusion matrix and curves on the test set
# ==============================================================================

cm = confusion_matrix(c_test, c_pred_test)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["Predicted not popular", "Predicted popular"], yticklabels=["Actual not popular", "Actual popular"])
axes[0].set_title(f"Confusion matrix (threshold {BEST_THRESHOLD:.2f})")
fpr, tpr, _ = roc_curve(c_test, c_proba_test)
axes[1].plot(fpr, tpr, label=f"ROC-AUC = {test_clf['ROC-AUC']:.3f}")
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
axes[1].legend()
prec, rec, _ = precision_recall_curve(c_test, c_proba_test)
axes[2].plot(rec, prec, label=f"PR-AUC = {test_clf['PR-AUC']:.3f}")
axes[2].axhline(c_test.mean(), color="black", ls="--", label="Random guess")
axes[2].set(title="Precision-recall curve (test)", xlabel="Recall", ylabel="Precision")
axes[2].legend()
save_fig("test_classifier")
print(cm)

# ==============================================================================
# 13.2 Looking at the regression errors
# ==============================================================================

residuals = y_test - y_pred_test
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].scatter(y_test, y_pred_test, alpha=0.4)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
axes[0].set(xlabel="Actual log views", ylabel="Predicted log views", title="Predicted vs actual (test)")
axes[1].scatter(y_pred_test, residuals, alpha=0.4)
axes[1].axhline(0, color="r", ls="--")
axes[1].set(xlabel="Predicted log views", ylabel="Residual", title="Residuals")
axes[2].hist(residuals, bins=30)
axes[2].set(xlabel="Residual", title="Distribution of residuals")
save_fig("test_regression_residuals")

print(f"Mean residual: {residuals.mean():.3f} | Share of predictions within a factor of 3 (|residual| < ln 3): "
      f"{(residuals.abs() < np.log(3)).mean():.1%}")

# ==============================================================================
# 13.3 Saving the predictions
# ==============================================================================

test_predictions = df.iloc[test_idx][["video_id", "title", "channel", "category"]].copy()
test_predictions["actual_views"] = np.expm1(y_test).round(0)
test_predictions["predicted_views"] = np.expm1(y_pred_test).round(0)
test_predictions["residual_log"] = np.round(residuals, 3)
test_predictions["popular_actual"] = c_test.values
test_predictions["popular_predicted"] = c_pred_test
test_predictions["popular_probability"] = np.round(c_proba_test, 3)
test_predictions.to_csv(os.path.join(DATA_DIR, "youtube_test_predictions.csv"), index=False)

final_results = pd.DataFrame([{"Task": "Regression", "Model": BEST_REG_NAME, **test_reg},
                              {"Task": "Regression", "Model": "Baseline (mean)", **test_base},
                              {"Task": "Classification", "Model": f"{BEST_CLF_NAME} (threshold {BEST_THRESHOLD:.2f})", **test_clf}])
final_results.to_csv(os.path.join(DATA_DIR, "final_test_results.csv"), index=False)
print(test_predictions.head(10))

# ==============================================================================
# 14. Model interpretation
# ==============================================================================

# ==============================================================================
# 14.1 Permutation importance of the final models
# ==============================================================================

perm_reg = permutation_importance(final_reg, X_test, y_test, scoring="r2", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
perm_clf = permutation_importance(final_clf, X_test, c_test, scoring="average_precision", n_repeats=20,
                                  random_state=RANDOM_STATE, n_jobs=-1)
importance = pd.DataFrame({"Regression (drop in R²)": perm_reg.importances_mean,
                           "Classification (drop in PR-AUC)": perm_clf.importances_mean}, index=FEATURES)
print(importance.sort_values("Regression (drop in R²)", ascending=False).round(3))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, result, title in [(axes[0], perm_reg, f"{BEST_REG_NAME}: drop in R²"),
                          (axes[1], perm_clf, f"{BEST_CLF_NAME}: drop in PR-AUC")]:
    order_idx = result.importances_mean.argsort()
    ax.boxplot(result.importances[order_idx].T, orientation="horizontal", tick_labels=np.array(FEATURES)[order_idx])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=f"Permutation importance on the test set\n{title}")
save_fig("permutation_importance")

# ==============================================================================
# 14.2 Linear and logistic regression coefficients
# ==============================================================================

# use the chosen regression model if it is linear, otherwise Ridge
LIN_NAME = BEST_REG_NAME if BEST_REG_NAME in ("Linear Regression", "Ridge", "Lasso") else "Ridge"
lin = clone(reg_models[LIN_NAME]).fit(X_dev, y_dev)
logit = clone(clf_models["Logistic Regression"]).fit(X_dev, c_dev)
names = lin.named_steps["prep"].get_feature_names_out()
coefs = pd.DataFrame({f"{LIN_NAME} (log views)": lin.named_steps["model"].coef_,
                      "Logistic Regression (log-odds popular)": logit.named_steps["model"].coef_[0]},
                     index=[n.split("__", 1)[1].replace("_sklearn", "") for n in names])
coefs = coefs.reindex(coefs[f"{LIN_NAME} (log views)"].abs().sort_values(ascending=False).index)
print(coefs.round(3))

fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
for ax, col in zip(axes, coefs.columns):
    coefs[col][::-1].plot(kind="barh", ax=ax, color=np.where(coefs[col][::-1] > 0, "tab:blue", "tab:red"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(col)
save_fig("linear_coefficients")

# ==============================================================================
# 14.3 Reading a decision tree
# ==============================================================================

tree_clf = clone(clf_models["Decision Tree"]).fit(X_dev, c_dev)
tree_names = [n.split("__", 1)[1].replace("_sklearn", "") for n in tree_clf.named_steps["prep"].get_feature_names_out()]
fig, ax = plt.subplots(figsize=(20, 8))
tree.plot_tree(tree_clf.named_steps["model"], feature_names=tree_names, class_names=["not popular", "popular"],
               max_depth=3, filled=True, fontsize=8, ax=ax)
ax.set_title("Decision tree for popularity (first 3 levels)")
save_fig("decision_tree")
print(tree.export_text(tree_clf.named_steps["model"], feature_names=tree_names, max_depth=2))

# ==============================================================================
# 14.4 Where does the regression model go wrong?
# ==============================================================================

errors = test_predictions.assign(abs_residual=test_predictions["residual_log"].abs())
print("Mean absolute error (log views) by category on the test set:")
print(errors.groupby("category")["abs_residual"].agg(["count", "mean"]).sort_values("mean", ascending=False).round(2))

print("\nMean residual by channel on the test set (positive = the model under-predicts):")
print(errors.groupby("channel")["residual_log"].agg(["count", "mean"]).sort_values("mean").round(2))

print("\nThe 10 largest errors:")
print(errors.nlargest(10, "abs_residual")[["title", "channel", "actual_views", "predicted_views", "residual_log"]])

# ==============================================================================
# 15. Unsupervised learning: K-means clustering and PCA
# ==============================================================================

# ==============================================================================
# 15.1 How many clusters? Elbow method and silhouette score
# ==============================================================================

CLUSTER_FEATURES = ["log_subscribers", "log_age_days", "log_duration", "title_length", "n_tags"]
X_cluster = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[CLUSTER_FEATURES]))

k_range = range(2, 11)
wcss, silhouettes = [], []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_cluster)
    wcss.append(km.inertia_)
    silhouettes.append(silhouette_score(X_cluster, km.labels_))
print(pd.DataFrame({"k": list(k_range), "WCSS": np.round(wcss, 1), "Silhouette": np.round(silhouettes, 3)}).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(k_range, wcss, marker="o", color="purple")
axes[0].set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="WCSS (inertia)")
axes[1].plot(k_range, silhouettes, marker="o", color="green")
axes[1].set(title="Silhouette score", xlabel="Number of clusters (k)", ylabel="Silhouette")
for ax in axes:
    ax.grid(True)
save_fig("elbow_silhouette")

K_BEST = 4
kmeans = KMeans(n_clusters=K_BEST, n_init=10, random_state=RANDOM_STATE)
df["cluster"] = kmeans.fit_predict(X_cluster)

profile = df.groupby("cluster").agg(videos=("video_id", "count"), mean_log_views=("log_views", "mean"),
                                    median_subscribers_M=("subscribers", lambda s: s.median() / 1e6),
                                    median_age_days=("age_days", "median"), median_duration_min=("duration_min", "median"),
                                    mean_title_length=("title_length", "mean"), mean_n_tags=("n_tags", "mean"),
                                    share_popular=("popular", "mean"))
df[["video_id", "title", "channel", "cluster"]].to_csv(os.path.join(DATA_DIR, "youtube_clusters.csv"), index=False)
print(profile.round(2))

# ==============================================================================
# 15.2 PCA: seeing the clusters in two dimensions
# ==============================================================================

pca = PCA(random_state=RANDOM_STATE).fit(X_cluster)
print("Explained variance ratio:", np.round(pca.explained_variance_ratio_, 3))
print("Cumulative               :", np.round(np.cumsum(pca.explained_variance_ratio_), 3))
loadings = pd.DataFrame(pca.components_[:2].T, index=CLUSTER_FEATURES, columns=["PC1", "PC2"])
print("\nLoadings:")
print(loadings.round(3))

X_all_numeric = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[NUMERIC_FEATURES]))
pca_all = PCA(random_state=RANDOM_STATE).fit(X_all_numeric)
cum_all = np.cumsum(pca_all.explained_variance_ratio_)
print(f"\nAll 14 numeric features: {np.argmax(cum_all >= 0.8) + 1} components keep 80% and "
      f"{np.argmax(cum_all >= 0.9) + 1} keep 90% of the variation")

X_pca = pca.transform(X_cluster)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, 6), pca.explained_variance_ratio_, label="Each component")
axes[0].plot(range(1, 6), np.cumsum(pca.explained_variance_ratio_), marker="o", color="red", label="Cumulative")
axes[0].set(title="PCA: explained variance", xlabel="Component", ylabel="Explained variance ratio")
axes[0].legend()
scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=df["cluster"], cmap="viridis", alpha=0.6)
centres = pca.transform(kmeans.cluster_centers_)
axes[1].scatter(centres[:, 0], centres[:, 1], c="red", marker="X", s=200, label="Centroids")
axes[1].set(title="Videos on the first two components (colour = cluster)", xlabel="PC1", ylabel="PC2")
axes[1].legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
save_fig("pca_clusters")

# ==============================================================================
# 16. Robustness checks: how much do the scores depend on the split?
# ==============================================================================

def check(splitter, name, X_all=X, y_r=y_reg, y_c=y_clf, use_groups=False):
    """Re-train copies of the chosen models on every split and return the test scores."""
    rows = []
    split_iter = splitter.split(X_all, y_r, groups) if use_groups else splitter.split(X_all, y_r)
    for tr, te in split_iter:
        reg = clone(reg_models[BEST_REG_NAME]).fit(X_all.iloc[tr], y_r.iloc[tr])
        clf = clone(clf_models[BEST_CLF_NAME]).fit(X_all.iloc[tr], y_c.iloc[tr])
        proba = clf.predict_proba(X_all.iloc[te])[:, 1]
        rows.append({"Split": name, "R2": r2_score(y_r.iloc[te], reg.predict(X_all.iloc[te])),
                     "RMSE": np.sqrt(mean_squared_error(y_r.iloc[te], reg.predict(X_all.iloc[te]))),
                     "F1": f1_score(y_c.iloc[te], (proba >= BEST_THRESHOLD).astype(int), zero_division=0),
                     "ROC-AUC": roc_auc_score(y_c.iloc[te], proba), "PR-AUC": average_precision_score(y_c.iloc[te], proba)})
    return rows

class TimeSplit:
    """One split: the oldest 80% of the videos for training, the newest 20% for testing (df is sorted by date)."""
    def split(self, X_all, y=None, groups=None):
        cut = int(len(X_all) * 0.8)
        yield np.arange(cut), np.arange(cut, len(X_all))

robust = pd.DataFrame(
    check(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE), "Random split (5-fold)")
    + check(GroupShuffleSplit(n_splits=20, test_size=0.2, random_state=RANDOM_STATE), "Channel split (20 repeats)", use_groups=True)
    + check(TimeSplit(), "Time split (newest 20%)"))

robust_summary = robust.groupby("Split", sort=False).agg(["mean", "std", "min", "max"]).round(3)
robust_summary.to_csv(os.path.join(DATA_DIR, "robustness_results.csv"))
print(robust_summary[["R2", "RMSE", "F1", "ROC-AUC"]])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=robust, x="Split", y="R2", ax=axes[0])
sns.stripplot(data=robust, x="Split", y="R2", ax=axes[0], color="black", size=4)
axes[0].axhline(0, color="red", ls="--", label="Baseline (always the mean)")
axes[0].set(title=f"Regression ({BEST_REG_NAME}): R² by type of split", xlabel="")
axes[0].legend()
sns.boxplot(data=robust, x="Split", y="ROC-AUC", ax=axes[1])
sns.stripplot(data=robust, x="Split", y="ROC-AUC", ax=axes[1], color="black", size=4)
axes[1].axhline(0.5, color="red", ls="--", label="Random guessing")
axes[1].set(title=f"Classification ({BEST_CLF_NAME}): ROC-AUC by type of split", xlabel="")
axes[1].legend()
for ax in axes:
    ax.tick_params(axis="x", rotation=10)
save_fig("robustness")

# ==============================================================================
# 17. Summary of the results
# ==============================================================================

print("=== SUMMARY ===")
print(f"Videos: {len(df)} | Channels: {df['channel_id'].nunique()} | Features: {len(FEATURES)}")
print(f"Split by channel: train {len(train_idx)}, validation {len(val_idx)}, test {len(test_idx)} videos")
print(f"\n1) Regression     : {BEST_REG_NAME} -> predicted log views")
print(f"   test (new channels): R2 = {test_reg['R2']:.3f} | RMSE = {test_reg['RMSE']:.3f} | MAE = {test_reg['MAE']:.3f}"
      f" (baseline RMSE = {test_base['RMSE']:.3f})")
print(f"2) Classification : {BEST_CLF_NAME}, threshold {BEST_THRESHOLD:.2f} -> popular / not popular")
print(f"   test (new channels): F1 = {test_clf['F1']:.3f} | ROC-AUC = {test_clf['ROC-AUC']:.3f} | "
      f"PR-AUC = {test_clf['PR-AUC']:.3f} | recall = {test_clf['Recall']:.3f} | precision = {test_clf['Precision']:.3f}")
print(f"3) K-means        : {K_BEST} clusters of similar videos")
print("\nRobustness (mean over the splits):")
print(robust.groupby("Split", sort=False)[["R2", "F1", "ROC-AUC"]].mean().round(3))

# ==============================================================================
# 18. Conclusions
# ==============================================================================

# ==============================================================================
# Limitations
# ==============================================================================

# ==============================================================================
# 19. What next? (Experimentation)
# ==============================================================================
