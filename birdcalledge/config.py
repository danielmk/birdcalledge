import platform
import pathlib

# The OIST bucket. On Windows the UNC path is used rather than a mapped drive,
# so nothing depends on which letter the share happens to be mounted under.
if platform.system() == 'Windows':
    bucket_root = pathlib.Path("//bucket.oist.jp/bucket/FukaiU/danielmk")
elif platform.system() == 'Linux':
    bucket_root = pathlib.Path("/bucket/FukaiU/danielmk")

# The raw OKEON archive, laid out as SITE/YEAR/SITE_YYYYMMDD_HHMMSS.flac.
# Renamed from "birdcalledgeraw", which no longer exists.
okeon_bucket = bucket_root / "okeon"

# Local copies of recordings, for machines without the bucket (the dev kit's
# PC): data/raw_audio/<name>.flac in this repository, flat or laid out like
# the archive. Looked in before the bucket (annotation.recording_path).
raw_audio_dir = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw_audio"

# The BirdNET survey over that archive: all_detections.csv and the per-site runs.
birdnet_bucket = bucket_root / "okeon_birdnet"

colors_oist = ['#C70019', '#0D6B9A', '#EE9A20', '#6389A5', '#EA521C', '#8A963F']

colors_diverging = ['#b2182b', '#ef8a62', '#fddbc7', '#d1e5f0', '#67a9cf', '#2166ac']

colors_qual = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33']

