"""deploy/ground/aws/ground-uplink.cloudformation.yaml, checked offline: which uploads reach the ingest,
which old copies expire, and that a job given up on raises an alarm."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import yaml

from product_pipeline import ground_ingest

REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "deploy" / "ground" / "aws" / "ground-uplink.cloudformation.yaml"
GROUND_DIR = REPO / "deploy" / "ground"
if str(GROUND_DIR) not in sys.path:
    sys.path.insert(0, str(GROUND_DIR))
uplink = importlib.import_module("skillytics_ground.uplink")


class _CfnLoader(yaml.SafeLoader):
    """Reads CloudFormation's short tags (!Ref, !GetAtt, ...) as {"Ref": ...}, {"GetAtt": ...}."""


def _tag(loader: yaml.SafeLoader, suffix: str, node: yaml.Node):
    if isinstance(node, yaml.ScalarNode):
        return {suffix: loader.construct_scalar(node)}
    if isinstance(node, yaml.SequenceNode):
        return {suffix: loader.construct_sequence(node, deep=True)}
    return {suffix: loader.construct_mapping(node, deep=True)}


_CfnLoader.add_multi_constructor("!", _tag)


def _template() -> dict:
    return yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=_CfnLoader)


def _resources(template: dict, kind: str) -> dict:
    return {name: res for name, res in template["Resources"].items() if res["Type"] == kind}


def _notified(template: dict, key: str) -> bool:
    configs = template["Resources"]["DataBucket"]["Properties"]["NotificationConfiguration"]["QueueConfigurations"]
    for config in configs:
        rules = {rule["Name"]: rule["Value"] for rule in config["Filter"]["S3Key"]["Rules"]}
        if key.startswith(rules.get("prefix", "")) and key.endswith(rules.get("suffix", "")):
            return True
    return False


def _event(key: str) -> str:
    record = {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put"}
    record["s3"] = {"bucket": {"name": "b"}, "object": {"key": key}}
    return json.dumps({"Records": [record]})


def test_the_ingest_hears_of_uploads_and_slice_failures_but_not_the_rig_heartbeat(tmp_path: Path) -> None:
    template = _template()
    heard = {
        "ingest/prokick/m1/cam0/seg_00000.json": "segment",
        "ingest/prokick/m1/manifest.json": "manifest",
        "matches/prokick/m1/live/slices/slice_0003/failed.json": "slice_failure",
    }
    for key, kind in heard.items():
        assert _notified(template, key), key
        assert ground_ingest.event_locations(_event(key)) == [("b", key, kind)]
    heartbeat = uplink.Uplink(None, uplink.Settings(bucket="b", ground_id="prokick", spool=tmp_path)).status_key()
    for key in (
        heartbeat,  # rewritten every minute
        "ingest/prokick/m1/cam0/seg_00000.h264",
        "matches/prokick/m1/live/state.json",  # the ingest's own writes
        "matches/prokick/m1/ingest_status.json",
        "matches/prokick/m1/live/slices/slice_0003/done.json",
    ):
        assert not _notified(template, key), key
    # The rig may write its heartbeat there, and nothing else outside its ground's ingest/ prefix.
    statements = template["Resources"]["RigUploadPolicy"]["Properties"]["PolicyDocument"]["Statement"]
    assert sorted(statement["Resource"]["Sub"] for statement in statements) == [
        "arn:aws:s3:::${BucketName}/ingest/${GroundId}/*",
        "arn:aws:s3:::${BucketName}/rigs/${GroundId}/status.json",
    ]
    assert heartbeat == "rigs/prokick/status.json"


def test_old_copies_of_small_state_files_expire_but_segments_and_videos_keep_theirs() -> None:
    rules = _template()["Resources"]["DataBucket"]["Properties"]["LifecycleConfiguration"]["Rules"]
    assert not any("ExpirationInDays" in rule or "ExpirationDate" in rule for rule in rules)  # no current copy
    expiring = [rule for rule in rules if "NoncurrentVersionExpiration" in rule]

    def old_copies_expire(key: str, size: int) -> bool:
        return any(
            key.startswith(rule["Prefix"]) and size < int(rule.get("ObjectSizeLessThan", 10**18)) for rule in expiring
        )

    assert old_copies_expire("rigs/prokick/status.json", 1_000)
    assert old_copies_expire("matches/prokick/m1/live/state.json", 80_000)
    assert old_copies_expire("matches/prokick/m1/ingest_status.json", 20_000)
    assert not old_copies_expire("ingest/prokick/m1/cam0/seg_00000.h264", 75_000_000)
    assert not old_copies_expire("ingest/prokick/m1/manifest.json", 30_000)
    assert not old_copies_expire("matches/prokick/m1/video/cam0.mp4", 4_500_000_000)
    assert not old_copies_expire("grounds/prokick/ground.json", 3_000)  # which calibration ran, kept


def test_every_dead_letter_queue_raises_an_alarm() -> None:
    template = _template()
    queues = _resources(template, "AWS::SQS::Queue")
    dead_letter_queues = {
        queue["Properties"]["RedrivePolicy"]["deadLetterTargetArn"]["GetAtt"].split(".")[0]
        for queue in queues.values()
        if "RedrivePolicy" in queue["Properties"]
    }
    assert dead_letter_queues == {
        "PipelineJobsDeadLetterQueue",
        "GroundIngestDeadLetterQueue",
        "FinishJobsDeadLetterQueue",
    }
    watched = set()
    for alarm in _resources(template, "AWS::CloudWatch::Alarm").values():
        props = alarm["Properties"]
        assert props["Namespace"] == "AWS/SQS" and props["MetricName"] == "ApproximateNumberOfMessagesVisible"
        assert props["Threshold"] == 0 and props["ComparisonOperator"] == "GreaterThanThreshold"
        assert props["TreatMissingData"] == "notBreaching"
        assert props["AlarmActions"] == [{"Ref": "DeadLetterAlarmTopic"}]
        assert props["Dimensions"][0]["Name"] == "QueueName"
        watched.add(props["Dimensions"][0]["Value"]["GetAtt"])
    assert watched == {f"{name}.QueueName" for name in dead_letter_queues}
    topic = template["Resources"]["DeadLetterAlarmTopic"]["Properties"]
    assert topic["Subscription"]["If"][0] == "HasAlarmEmail"  # an email only when one is given


def test_live_finishes_have_a_queue_of_their_own_that_the_workers_can_use() -> None:
    template = _template()
    finish = template["Resources"]["FinishJobsQueue"]["Properties"]
    assert finish["VisibilityTimeout"] == 900  # job_worker extends a running finish's message
    assert finish["RedrivePolicy"]["maxReceiveCount"] == 3
    assert template["Outputs"]["FinishJobsQueueUrl"]["Value"] == {"Ref": "FinishJobsQueue"}
    statements = {
        statement["Sid"]: statement
        for statement in template["Resources"]["WorkerPolicy"]["Properties"]["PolicyDocument"]["Statement"]
    }
    assert {"GetAtt": "FinishJobsQueue.Arn"} in statements["ConsumeQueues"]["Resource"]
    # The ingest queues a finish whose slices were already done; otherwise the last slice's worker does.
    assert {"GetAtt": "FinishJobsQueue.Arn"} in statements["QueueJobs"]["Resource"]
