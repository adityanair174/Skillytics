"""Starts the cloud machines a match needs (the Lambda in deploy/aws/autoscale/compute.cloudformation.yaml).

An EventBridge rule runs it every minute. It reads the three queues and the account's GPU quota, and
raises each Auto Scaling group's desired count to the work waiting:

    cap           = min(the slice group's MaxSize, GPU quota vCPUs // vCPUs per slice worker)
    slice workers = min(cap, slices waiting + slices running + slices in the upload events the ingest
                             has not read, UPLOAD_EVENTS_PER_SLICE events to a slice, rounded up)
    match machine = 1 if any queue has a message waiting or running, else 0

Upload events the ingest has not read pile up while the match machine (which runs the ingest) boots,
about two a minute while a match uploads, so the T4s start with the first upload instead of once its
first slices exist. While the ingest runs it reads them within seconds. A slice takes about five of
them, so a whole recorded match uploaded at once (a replay, or a rig catching up after its connection
came back) starts T4s for its slices, not one per event: on 2026-11-24 a 5-minute match (11 events,
5 slices) started 10 T4s, half of which found nothing to do.

It never lowers a count. Every machine is protected from scale-in and leaves by itself when it has
nothing to do (deploy/aws/pilot/autostop.sh), taking one off its group's count, so a busy machine is
never ended by the group.

    aws lambda invoke --function-name skillytics-scaler --payload '{"dry_run": true}' \\
        --cli-binary-format raw-in-base64-out out.json   # what it would start, starting nothing
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

GPU_QUOTA_CODE = "L-DB2E81BA"  # EC2 "Running On-Demand G and VT instances", in vCPUs
# Upload events in one live slice: 4,440 frames (148 s) are about 2.5 one-minute segments per camera, each
# landing as one sidecar event (gpu/live_slices.py LivePlan, deploy/ground/record_match.py).
UPLOAD_EVENTS_PER_SLICE = 5


@dataclass(frozen=True)
class Queue:
    visible: int = 0
    in_flight: int = 0

    @property
    def total(self) -> int:
        return self.visible + self.in_flight


@dataclass(frozen=True)
class Group:
    name: str
    desired: int
    max_size: int


@dataclass(frozen=True)
class Change:
    group: str
    desired: int
    target: int

    @property
    def raises(self) -> bool:
        return self.target > self.desired


def slice_cap(max_size: int, quota_vcpus: Optional[float], vcpus_per_worker: int) -> int:
    """How many slice workers may run: the group's MaxSize, and no more than the GPU quota allows.
    Without the quota (the lookup failed) the group's MaxSize; a launch over the quota then fails and
    the group retries."""
    if quota_vcpus is None:
        return max_size
    return max(0, min(max_size, int(quota_vcpus // max(1, vcpus_per_worker))))


def plan(
    ingest: Queue,
    jobs: Queue,
    finish: Queue,
    slices: Group,
    match: Group,
    quota_vcpus: Optional[float],
    vcpus_per_worker: int,
) -> List[Change]:
    """Each group's count now and the count the work wants. A group is changed only when the target is
    higher (Change.raises): machines lower the count themselves as they leave."""
    cap = slice_cap(slices.max_size, quota_vcpus, vcpus_per_worker)
    upload_slices = -(-ingest.visible // UPLOAD_EVENTS_PER_SLICE)  # rounded up: one event starts a T4
    slice_target = min(cap, jobs.total + upload_slices)
    match_target = min(match.max_size, 1 if ingest.total + jobs.total + finish.total > 0 else 0)
    return [
        Change(slices.name, slices.desired, slice_target),
        Change(match.name, match.desired, match_target),
    ]


def read_queue(sqs: Any, queue_url: str) -> Queue:
    names = ["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"]
    attributes = sqs.get_queue_attributes(QueueUrl=queue_url, AttributeNames=names)["Attributes"]
    return Queue(int(attributes.get(names[0], 0)), int(attributes.get(names[1], 0)))


def read_groups(autoscaling: Any, names: List[str]) -> Dict[str, Group]:
    response = autoscaling.describe_auto_scaling_groups(AutoScalingGroupNames=names)
    groups = {
        group["AutoScalingGroupName"]: Group(
            group["AutoScalingGroupName"], int(group["DesiredCapacity"]), int(group["MaxSize"])
        )
        for group in response.get("AutoScalingGroups", [])
    }
    missing = [name for name in names if name not in groups]
    if missing:
        raise RuntimeError(f"no Auto Scaling group named {', '.join(missing)}")
    return groups


def read_quota(quotas: Any, quota_code: str) -> Optional[float]:
    try:
        return float(quotas.get_service_quota(ServiceCode="ec2", QuotaCode=quota_code)["Quota"]["Value"])
    except Exception as exc:  # the scaler still starts machines, up to the group's MaxSize
        print(json.dumps({"warning": f"GPU quota {quota_code} unreadable: {exc}"}))
        return None


def run(
    sqs: Any,
    autoscaling: Any,
    quotas: Any,
    env: Dict[str, str],
    dry_run: bool = False,
) -> Dict[str, Any]:
    ingest = read_queue(sqs, env["INGEST_QUEUE_URL"])
    jobs = read_queue(sqs, env["JOBS_QUEUE_URL"])
    finish = read_queue(sqs, env["FINISH_QUEUE_URL"])
    groups = read_groups(autoscaling, [env["SLICE_GROUP"], env["MATCH_GROUP"]])
    quota = read_quota(quotas, env.get("GPU_QUOTA_CODE", GPU_QUOTA_CODE))
    vcpus = int(env.get("SLICE_WORKER_VCPUS", "4"))
    changes = plan(ingest, jobs, finish, groups[env["SLICE_GROUP"]], groups[env["MATCH_GROUP"]], quota, vcpus)
    started = []
    for change in changes:
        if not change.raises:
            continue
        if not dry_run:
            autoscaling.set_desired_capacity(
                AutoScalingGroupName=change.group, DesiredCapacity=change.target, HonorCooldown=False
            )
        started.append({"group": change.group, "from": change.desired, "to": change.target})
    summary = {
        "queues": {
            name: {"visible": queue.visible, "in_flight": queue.in_flight}
            for name, queue in (("ingest", ingest), ("jobs", jobs), ("finish", finish))
        },
        "gpu_quota_vcpus": quota,
        "groups": {change.group: {"desired": change.desired, "target": change.target} for change in changes},
        "raised": started,
        "dry_run": dry_run,
    }
    print(json.dumps(summary))
    return summary


def handler(event: Any, context: Any) -> Dict[str, Any]:
    import boto3

    dry_run = bool(isinstance(event, dict) and event.get("dry_run"))
    return run(
        boto3.client("sqs"),
        boto3.client("autoscaling"),
        boto3.client("service-quotas"),
        dict(os.environ),
        dry_run=dry_run,
    )
