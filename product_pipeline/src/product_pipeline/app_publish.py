"""Put a finished match in the player app (app.skillytics.pro) without a deploy.

The live finish (gpu/live_slices.process_live_finish) calls publish_finish once its outputs are in
S3: the match bundle is built from the outputs and the whole videos (app_bundle.py), the slices' app
footage goes with it, and everything is written to the app's store, a Cloudflare R2 bucket the app
reads through its Pages binding (player-app/edge/store.ts):

    matches/<match>/runs/<run>/...   one folder per run of the match, never written over
    catalog/<match>.json             the app's entry for the match, written last: the match
                                     appears in the app once every file is there

<match> is the app's id for the match: the ground and the Pi's match id in lowercase
(`prokick` + `2026-11-15_19-02-11_a1b2c3` -> `prokick-2026-11-15-19-02-11-a1b2c3`). Players' taps
are filed under it in the tag store (player-app/edge/tags.ts), where `player_tags seeds` reads them.
A re-run of the finish (with player tags, say) publishes a new run of the same match, and the app
moves to it: a player's claim follows their tags.

Only grounds whose registry entry records consent publish (`app: {publish: true, consent: ...}`, see
ground_ingest.publish_ground): the bundle holds frames, crops and footage of real players. A publish
that fails never fails the finish: the result is recorded in the finish's job_status.json and the
publish can be run again from S3 (`product-app-publish publish --from-s3 ...`).

The store's credentials never travel with a job: the finish reads them from an SSM SecureString
parameter (STORE_PARAMETER: a JSON object with endpoint_url, bucket, access_key_id and
secret_access_key; R2 token scoped to the app's bucket).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

CATALOG_SCHEMA = "skillytics_app_catalog_entry/1"
STORE_PARAMETER = "/skillytics/app-store"
STORE_ENV = "SKILLYTICS_APP_STORE"  # a store for this machine instead (dir:<path>, ssm:<name>)
MAX_ID = 64  # the tag store's limit for a match id
CAMERAS = ("left", "right")
# What publishing needs from a run's outputs (the rest of the outputs stay in S3).
RUN_FILES = (
    "run_manifest.json",
    "post_game_report.json",
    "player_metrics.json",
    "field_map_timeline_polished.json",
    "ball_timeline.json",
    "global_tracks_timeline.json",
    "detections_left_tracks.json",
    "detections_right_tracks.json",
)

Log = Callable[[str], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- naming a match -------------------------------------------------------------------------------
def app_match_id(ground_id: str, match_id: str) -> str:
    """The app's id for a match: lowercase letters, digits and dashes, at most 64 characters."""
    slug = re.sub(r"[^a-z0-9]+", "-", f"{ground_id}_{match_id}".lower()).strip("-")
    if not slug:
        raise ValueError(f"no usable id in {ground_id!r} / {match_id!r}")
    if len(slug) > MAX_ID:
        digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:8]
        slug = f"{slug[: MAX_ID - 9].rstrip('-')}-{digest}"
    return slug


def match_started(match_id: str) -> Optional[datetime]:
    """The local start time in the Pi's match id (`2026-11-15_19-02-11_a1b2c3`); None without one, or
    when the year shows the Pi had no clock."""
    found = re.match(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})", match_id)
    if not found:
        return None
    try:
        started = datetime(*(int(part) for part in found.groups()))
    except ValueError:
        return None
    return started if started.year >= 2020 else None


def describe_match(ground_id: str, match_id: str, venue: str, published_at: datetime) -> Dict[str, Any]:
    """Title, words and order for the app's match list. A day, never a time of day (the app's rule:
    a ground's clock can be wrong about the hour); the order is the start time, to the second. The
    title is the day alone: the app shows the venue next to it."""
    day = match_started(match_id) or published_at.replace(tzinfo=None)
    return {
        "title": f"{day:%a} {day.day} {day:%b}",
        "when": f"{day:%A} {day.day} {day:%B %Y}",
        "order": int(day.strftime("%Y%m%d%H%M%S")),
        "month": f"{day:%B %Y}",
        "occasion": f"A match at {venue}",
    }


def run_folder(bundle: Dict[str, Any]) -> str:
    """A run's folder in the store: the run's own time (its outputs' created_at), so a second run of the
    same match never writes over the first, and publishing the same run again writes the same files."""
    run = str(bundle["identity"]["run"])
    stamp = re.sub(r"[^0-9]", "", run.rsplit("@", 1)[-1])[:14]
    name = re.sub(r"[^a-z0-9]+", "-", run.rsplit("@", 1)[0].lower()).strip("-")
    tags = re.search(r"-tags-([a-z0-9-]+)$", name)
    return f"{stamp or 'run'}{'-tags-' + tags.group(1) if tags else ''}"


# ---- stores ---------------------------------------------------------------------------------------
def content_type(key: str) -> str:
    return {".json": "application/json", ".mp4": "video/mp4", ".jpg": "image/jpeg"}.get(
        Path(key).suffix.lower(), mimetypes.guess_type(key)[0] or "application/octet-stream"
    )


class DirStore:
    """A folder with the store's layout: the local demo and tests (`npm run dev` serves it)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def __repr__(self) -> str:
        return f"dir:{self.root}"

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"{key!r} is outside the store")
        return path

    def put_file(self, key: str, source: Path) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        try:
            os.link(source, target)  # footage is gigabytes: a second name, not a copy
        except OSError:
            shutil.copyfile(source, target)

    def put_json(self, key: str, payload: Dict[str, Any]) -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".partial")
        partial.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        partial.replace(target)

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def keys(self, prefix: str) -> List[str]:
        base = self._path(prefix) if prefix.strip("/") else self.root.resolve()
        start = base if base.is_dir() else base.parent
        root = self.root.resolve()
        found = [str(p.relative_to(root)) for p in start.rglob("*") if p.is_file()] if start.is_dir() else []
        return sorted(k for k in found if k.startswith(prefix))

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class S3Store:
    """An S3-compatible bucket: Cloudflare R2 (with its endpoint) in production."""

    def __init__(self, client: Any, bucket: str) -> None:
        self.client = client
        self.bucket = bucket

    def __repr__(self) -> str:
        return f"s3://{self.bucket}"

    def put_file(self, key: str, source: Path) -> None:
        self.client.upload_file(str(source), self.bucket, key, ExtraArgs={"ContentType": content_type(key)})

    def put_json(self, key: str, payload: Dict[str, Any]) -> None:
        body = (json.dumps(payload, indent=1) + "\n").encode("utf-8")
        self.client.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType="application/json")

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except Exception as error:  # botocore's NoSuchKey, without importing botocore here
            if getattr(error, "response", {}).get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                return None
            raise
        return json.loads(body)

    def keys(self, prefix: str) -> List[str]:
        keys: List[str] = []
        kwargs: Dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            listing = self.client.list_objects_v2(**kwargs)
            keys += [row["Key"] for row in listing.get("Contents", [])]
            if not listing.get("IsTruncated"):
                return keys
            kwargs["ContinuationToken"] = listing["NextContinuationToken"]

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)


def r2_store(config: Dict[str, Any]) -> S3Store:
    """A store from its settings: endpoint_url, bucket, access_key_id, secret_access_key."""
    import boto3
    from botocore.config import Config

    missing = [k for k in ("endpoint_url", "bucket", "access_key_id", "secret_access_key") if not config.get(k)]
    if missing:
        raise ValueError(f"the app store's settings lack {', '.join(missing)}")
    client = boto3.client(
        "s3",
        endpoint_url=config["endpoint_url"],
        aws_access_key_id=config["access_key_id"],
        aws_secret_access_key=config["secret_access_key"],
        region_name=config.get("region", "auto"),
        config=Config(signature_version="s3v4", retries={"max_attempts": 8, "mode": "standard"}),
    )
    return S3Store(client, config["bucket"])


def open_store(uri: str, region: Optional[str] = None) -> Any:
    """`dir:<path>` (or a plain path), or `ssm:<parameter>` holding the R2 settings."""
    if uri.startswith("ssm:"):
        import boto3

        ssm = boto3.client("ssm", region_name=region) if region else boto3.client("ssm")
        value = ssm.get_parameter(Name=uri[4:], WithDecryption=True)["Parameter"]["Value"]
        return r2_store(json.loads(value))
    if uri.startswith("s3://"):
        raise ValueError("give the app store as ssm:<parameter> (credentials stay out of the command line)")
    return DirStore(Path(uri[4:] if uri.startswith("dir:") else uri))


# ---- publishing -----------------------------------------------------------------------------------
def _footage_seconds(path: Path) -> Optional[float]:
    if shutil.which("ffprobe") is None:
        return None
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return float(probe.stdout.strip())
    except ValueError:
        return None


def catalog_entry(
    app_id: str, bundle: Dict[str, Any], describe: Dict[str, Any], path: str, ground_id: str, venue: str
) -> Dict[str, Any]:
    return {
        "schema": CATALOG_SCHEMA,
        "id": app_id,
        "title": describe["title"],
        "when": describe["when"],
        "order": describe["order"],
        "path": path,
        "run": bundle["identity"]["run"],
        "ground": ground_id,
        "venue": venue,
        "published_at_utc": _utc_now(),
        # For whoever reads the store; the app takes every status from match.json.
        "trust": {
            "overall": bundle["trust"]["overall"],
            "metrics": {key: value["status"] for key, value in bundle["trust"]["eligibility"].items()},
        },
    }


def upload(store: Any, files: Sequence[Tuple[str, Path]], entry: Dict[str, Any], log: Log = print) -> int:
    """Every file under the entry's path, then the catalog entry: the moment the match is in the app."""
    started = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in [pool.submit(store.put_file, entry["path"] + rel, source) for rel, source in files]:
            future.result()
    store.put_json(f"catalog/{entry['id']}.json", entry)
    size = sum(source.stat().st_size for _, source in files)
    log(
        f"published {entry['id']}: {len(files)} files, {size / 1e6:.1f} MB to {store!r} in {time.time() - started:.0f} s"
    )
    return size


def publish_run(
    *,
    outputs: Path,
    videos: Dict[str, Path],
    store: Any,
    ground_id: str,
    match_id: str,
    venue: str,
    work: Path,
    footage: Optional[Path] = None,
    run_name: Optional[str] = None,
    title: Optional[str] = None,
    log: Log = print,
) -> Dict[str, Any]:
    """Build a run's bundle and publish it; returns what was published."""
    from .app_bundle import MatchInfo, ReplayMisaligned, build_bundle, replay_doc, video_size, write_replay_doc

    started = time.time()
    app_id = app_match_id(ground_id, match_id)
    describe = describe_match(ground_id, match_id, venue, datetime.now(timezone.utc))
    if title:
        describe["title"] = title
    bundle_dir = Path(work) / "app_bundle"
    shutil.rmtree(bundle_dir, ignore_errors=True)
    bundle_dir.mkdir(parents=True)
    info = MatchInfo(
        match_id=app_id,
        title=describe["title"],
        venue=venue,
        occasion=describe["occasion"],
        month=describe["month"],
    )
    bundle = build_bundle(run_dir=Path(outputs), videos=videos, out=bundle_dir, info=info, run_name=run_name, log=log)

    # The Living Replay: the footage the slices encoded (outputs/replay/), and where everyone is in it.
    replay: Dict[str, Any] = {"included": False}
    clips = {camera: Path(footage) / f"{camera}.mp4" for camera in CAMERAS} if footage else {}
    if not clips or not all(path.is_file() for path in clips.values()):
        replay["reason"] = "no app footage in the outputs"
    else:
        expected = float(bundle["match"]["duration_s"])
        lengths = {camera: _footage_seconds(path) for camera, path in clips.items()}
        off = {c: s for c, s in lengths.items() if s is not None and abs(s - expected) > 1.0}
        if off:
            replay["reason"] = f"footage length {off} differs from the match's {expected:.1f} s"
        else:
            try:
                doc = replay_doc(Path(outputs), bundle, video_size(videos["left"]))
                write_replay_doc(bundle_dir, doc)
                replay = {"included": True, "frame_offsets": doc.get("frame_offsets")}
            except ReplayMisaligned as error:
                replay["reason"] = str(error)
    if not replay["included"]:
        log(f"no Living Replay for this match: {replay['reason']}")

    files = sorted((str(p.relative_to(bundle_dir)), p) for p in bundle_dir.rglob("*") if p.is_file())
    if replay["included"]:
        files += [(f"replay/{camera}.mp4", path) for camera, path in clips.items()]
    entry = catalog_entry(app_id, bundle, describe, f"matches/{app_id}/runs/{run_folder(bundle)}/", ground_id, venue)
    size = upload(store, files, entry, log)
    return {
        "status": "published",
        "match": app_id,
        "path": entry["path"],
        "run": entry["run"],
        "files": len(files),
        "bytes": size,
        "replay": replay,
        "trust": entry["trust"]["overall"],
        "seconds": round(time.time() - started, 1),
    }


def finish_app(profile_app: Optional[Dict[str, Any]], ground_id: str, match_id: str) -> Optional[Dict[str, Any]]:
    """What a match's finish job carries about the app, from the ground's profile (its `app` block)."""
    if not profile_app:
        return None
    return {**profile_app, "ground": ground_id, "match_id": match_id, "match": app_match_id(ground_id, match_id)}


def publish_finish(
    job: Dict[str, Any],
    outputs: Path,
    videos: Dict[str, Path],
    work: Path,
    open_store_: Optional[Callable[[str], Any]] = None,
    log: Log = print,
) -> Dict[str, Any]:
    """The finish's last step. Never raises: the result goes in the finish's job_status.json."""
    app = job.get("app") or {}
    if not app.get("publish") or not str(app.get("consent") or "").strip():
        return {
            "status": "skipped",
            "reason": "the ground's registry entry records no consent to show its matches in the app",
        }
    try:
        store = (open_store_ or open_store)(os.environ.get(STORE_ENV) or app.get("store") or f"ssm:{STORE_PARAMETER}")
        result = publish_run(
            outputs=outputs,
            videos=videos,
            store=store,
            ground_id=str(app["ground"]),
            match_id=str(app["match_id"]),
            venue=str(app.get("venue") or app["ground"]),
            work=work,
            footage=Path(outputs) / "replay",
            run_name=str(job.get("job_id") or ""),
            log=log,
        )
        return {**result, "consent": app["consent"]}
    except Exception as error:  # the outputs are safe in S3; a publish can run again from there
        log(f"app publish failed: {type(error).__name__}: {error}")
        return {"status": "failed", "error": f"{type(error).__name__}: {error}"[:800]}


def unpublish(store: Any, app_id: str, delete_files: bool = False) -> Dict[str, Any]:
    """Take a match out of the app's list (consent withdrawn, a bad run). Its files stay unless asked."""
    entry = store.get_json(f"catalog/{app_id}.json")
    store.delete(f"catalog/{app_id}.json")
    deleted = 0
    if delete_files:
        for key in store.keys(f"matches/{app_id}/"):
            store.delete(key)
            deleted += 1
    return {"match": app_id, "was_listed": entry is not None, "files_deleted": deleted}


def list_matches(store: Any) -> List[Dict[str, Any]]:
    entries = [store.get_json(key) for key in store.keys("catalog/") if key.endswith(".json")]
    return sorted((e for e in entries if e), key=lambda e: e.get("order", 0))


# ---- from S3 (publishing again after a failure) ---------------------------------------------------
def fetch_finished(s3: Any, bucket: str, base: str, work: Path, job_id: Optional[str] = None) -> Dict[str, Any]:
    """A finished live match's job, outputs and videos from S3, as publish_finish needs them."""
    from .gpu.live_slices import state_key
    from .job_worker import parse_s3_uri

    state = json.loads(s3.get_object(Bucket=bucket, Key=state_key(base))["Body"].read())
    job = dict(state.get("finish_job") or {})
    if not job:
        raise ValueError(f"s3://{bucket}/{state_key(base)} has no finish job")
    out_uri = job["output"]["s3_uri"].rstrip("/")
    if job_id and job_id != job["job_id"]:
        out_uri = f"{out_uri.rsplit('/', 1)[0]}/{job_id}"
        job["job_id"] = job_id
    out_bucket, prefix = parse_s3_uri(out_uri)
    outputs = Path(work) / "outputs"
    for name in RUN_FILES + ("replay/left.mp4", "replay/right.mp4"):
        dest = outputs / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            s3.download_file(out_bucket, f"{prefix}/outputs/{name}", str(dest))
        except Exception:
            if not name.startswith("replay/"):
                raise
    videos = {}
    for camera in CAMERAS:
        src_bucket, key = parse_s3_uri(job["input"][f"{camera}_video_s3_uri"])
        videos[camera] = Path(work) / "inputs" / f"{camera}.mp4"
        videos[camera].parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(src_bucket, key, str(videos[camera]))
    return {"job": job, "outputs": outputs, "videos": videos}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Put finished matches in the player app, or take them out.")
    sub = parser.add_subparsers(dest="command", required=True)

    pub = sub.add_parser("publish", help="Build a run's bundle and publish it to an app store.")
    pub.add_argument("--store", required=True, help="dir:<folder> (local) or ssm:<parameter> (R2 settings)")
    pub.add_argument("--region", default=None)
    source = pub.add_mutually_exclusive_group(required=True)
    source.add_argument("--outputs", type=Path, help="A run's output folder on this machine.")
    source.add_argument("--from-s3", help="s3://<bucket>/matches/<ground>/<match>: a finished live match.")
    pub.add_argument("--job-id", default=None, help="With --from-s3: another finish of the match (a re-run with tags).")
    pub.add_argument("--left-video", type=Path)
    pub.add_argument("--right-video", type=Path)
    pub.add_argument("--footage", type=Path, default=None, help="Folder with the app footage (left.mp4, right.mp4).")
    pub.add_argument("--ground", help="Ground id (with --outputs).")
    pub.add_argument("--match", help="The Pi's match id (with --outputs).")
    pub.add_argument("--venue", default=None)
    pub.add_argument("--title", default=None)
    pub.add_argument("--run-name", default=None)
    pub.add_argument("--work", type=Path, default=Path("/tmp/skillytics_app_publish"))

    unpub = sub.add_parser("unpublish", help="Take a match out of the app.")
    unpub.add_argument("--store", required=True)
    unpub.add_argument("--region", default=None)
    unpub.add_argument("--match", required=True, help="The app's id for the match.")
    unpub.add_argument("--delete-files", action="store_true", help="Also delete the match's files from the store.")

    listing = sub.add_parser("list", help="The matches in an app store.")
    listing.add_argument("--store", required=True)
    listing.add_argument("--region", default=None)

    args = parser.parse_args(argv)
    store = open_store(args.store, args.region)
    if args.command == "list":
        for entry in list_matches(store):
            print(f"{entry['id']}  {entry.get('title')}  {entry.get('path')}  {entry.get('trust', {}).get('overall')}")
        return 0
    if args.command == "unpublish":
        print(json.dumps(unpublish(store, args.match, args.delete_files)))
        return 0

    if args.from_s3:
        import boto3

        from .job_worker import parse_s3_uri

        bucket, base = parse_s3_uri(args.from_s3)
        s3 = boto3.client("s3", region_name=args.region) if args.region else boto3.client("s3")
        fetched = fetch_finished(s3, bucket, base.rstrip("/"), args.work, args.job_id)
        app = fetched["job"].get("app") or {}
        if not app.get("publish") or not app.get("consent"):
            raise SystemExit("this match's ground records no consent to show its matches in the app")
        result = publish_run(
            outputs=fetched["outputs"],
            videos=fetched["videos"],
            store=store,
            ground_id=app["ground"],
            match_id=app["match_id"],
            venue=app.get("venue") or app["ground"],
            work=args.work,
            footage=fetched["outputs"] / "replay",
            run_name=fetched["job"]["job_id"],
            title=args.title,
        )
    else:
        if not (args.left_video and args.right_video and args.ground and args.match):
            parser.error("--outputs needs --left-video, --right-video, --ground and --match")
        result = publish_run(
            outputs=args.outputs,
            videos={"left": args.left_video, "right": args.right_video},
            store=store,
            ground_id=args.ground,
            match_id=args.match,
            venue=args.venue or args.ground,
            work=args.work,
            footage=args.footage,
            run_name=args.run_name,
            title=args.title,
        )
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
