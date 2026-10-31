"""The machines that start themselves (deploy/aws/autoscale), checked offline: the scaler's rules, the
compute template, job_worker's idle exit and autostop.sh's slice and match modes (fake aws and docker)."""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from product_pipeline import job_worker

REPO = Path(__file__).resolve().parents[2]
AUTOSCALE = REPO / "deploy" / "aws" / "autoscale"
PILOT = REPO / "deploy" / "aws" / "pilot"
TEMPLATE = AUTOSCALE / "compute.cloudformation.yaml"
if str(AUTOSCALE / "scaler") not in sys.path:
    sys.path.insert(0, str(AUTOSCALE / "scaler"))
scaler = importlib.import_module("scaler")
Queue, Group = scaler.Queue, scaler.Group


# --- the scaler ---------------------------------------------------------------------------------

SLICES, MATCH = "skillytics-slice-workers", "skillytics-match"


def _plan(ingest=Queue(), jobs=Queue(), finish=Queue(), slices=0, match=0, quota=8.0, max_slices=10):
    changes = scaler.plan(ingest, jobs, finish, Group(SLICES, slices, max_slices), Group(MATCH, match, 1), quota, 4)
    return {change.group: change for change in changes}


def _targets(**kwargs):
    return {name: change.target for name, change in _plan(**kwargs).items()}


def test_the_gpu_quota_caps_the_slice_workers() -> None:
    assert scaler.slice_cap(10, 8.0, 4) == 2  # today's quota: two T4s
    assert scaler.slice_cap(10, 40.0, 4) == 10
    assert scaler.slice_cap(10, 64.0, 4) == 10  # never over the group's MaxSize
    assert scaler.slice_cap(10, 6.0, 4) == 1
    assert scaler.slice_cap(10, 0.0, 4) == 0
    assert scaler.slice_cap(10, None, 4) == 10  # quota unreadable: the group's MaxSize


def test_no_work_starts_nothing() -> None:
    assert _targets() == {SLICES: 0, MATCH: 0}


def test_the_first_uploads_start_the_match_machine_and_t4s_before_any_slice_exists() -> None:
    # The match machine (the ingest) is booting: upload events wait on the ingest queue.
    assert _targets(ingest=Queue(visible=1), quota=40.0) == {SLICES: 1, MATCH: 1}
    assert _targets(ingest=Queue(visible=6), quota=40.0) == {SLICES: 6, MATCH: 1}
    assert _targets(ingest=Queue(visible=30), quota=40.0) == {SLICES: 10, MATCH: 1}
    assert _targets(ingest=Queue(visible=30), quota=8.0) == {SLICES: 2, MATCH: 1}


def test_slices_waiting_and_running_each_want_a_worker() -> None:
    assert _targets(jobs=Queue(visible=3, in_flight=2), quota=40.0) == {SLICES: 5, MATCH: 1}
    assert _targets(jobs=Queue(visible=30, in_flight=10), quota=40.0) == {SLICES: 10, MATCH: 1}


def test_an_ingest_join_or_a_finish_keeps_only_the_match_machine() -> None:
    # A manifest's join holds its message in flight; the ingest reads new events within seconds.
    assert _targets(ingest=Queue(in_flight=1)) == {SLICES: 0, MATCH: 1}
    assert _targets(finish=Queue(visible=1)) == {SLICES: 0, MATCH: 1}
    assert _targets(finish=Queue(in_flight=1)) == {SLICES: 0, MATCH: 1}


def test_the_scaler_never_lowers_a_count() -> None:
    # Three slices running, five machines: the two idle ones leave by themselves.
    changes = _plan(jobs=Queue(in_flight=3), slices=5, match=1, quota=40.0)
    assert changes[SLICES].target == 3 and not changes[SLICES].raises
    assert not changes[MATCH].raises
    changes = _plan(jobs=Queue(visible=4, in_flight=3), slices=5, match=1, quota=40.0)
    assert changes[SLICES].raises and changes[SLICES].target == 7


class _Sqs:
    def __init__(self, depths):
        self.depths = depths

    def get_queue_attributes(self, QueueUrl, AttributeNames):
        assert AttributeNames == ["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"]
        visible, in_flight = self.depths[QueueUrl]
        return {"Attributes": {AttributeNames[0]: str(visible), AttributeNames[1]: str(in_flight)}}


class _AutoScaling:
    def __init__(self, desired):
        self.desired, self.set = dict(desired), []

    def describe_auto_scaling_groups(self, AutoScalingGroupNames):
        sizes = {SLICES: 10, MATCH: 1}
        groups = [
            {"AutoScalingGroupName": n, "DesiredCapacity": self.desired[n], "MaxSize": sizes[n]}
            for n in AutoScalingGroupNames
        ]
        return {"AutoScalingGroups": groups}

    def set_desired_capacity(self, AutoScalingGroupName, DesiredCapacity, HonorCooldown):
        self.set.append((AutoScalingGroupName, DesiredCapacity))
        self.desired[AutoScalingGroupName] = DesiredCapacity


class _Quotas:
    def __init__(self, vcpus=None):
        self.vcpus = vcpus

    def get_service_quota(self, ServiceCode, QuotaCode):
        assert (ServiceCode, QuotaCode) == ("ec2", "L-DB2E81BA")
        if self.vcpus is None:
            raise RuntimeError("AccessDenied")
        return {"Quota": {"Value": self.vcpus}}


ENV = {
    "INGEST_QUEUE_URL": "q/ingest",
    "JOBS_QUEUE_URL": "q/jobs",
    "FINISH_QUEUE_URL": "q/finish",
    "SLICE_GROUP": SLICES,
    "MATCH_GROUP": MATCH,
    "SLICE_WORKER_VCPUS": "4",
    "GPU_QUOTA_CODE": "L-DB2E81BA",
}


def test_run_raises_the_groups_and_a_dry_run_only_says_so(capsys) -> None:
    sqs = _Sqs({"q/ingest": (4, 0), "q/jobs": (0, 0), "q/finish": (0, 0)})
    autoscaling = _AutoScaling({SLICES: 0, MATCH: 0})
    summary = scaler.run(sqs, autoscaling, _Quotas(8.0), ENV, dry_run=True)
    assert autoscaling.set == []
    assert summary["raised"] == [{"group": SLICES, "from": 0, "to": 2}, {"group": MATCH, "from": 0, "to": 1}]
    assert json.loads(capsys.readouterr().out.strip())["dry_run"] is True

    scaler.run(sqs, autoscaling, _Quotas(8.0), ENV)
    assert autoscaling.set == [(SLICES, 2), (MATCH, 1)]
    scaler.run(sqs, autoscaling, _Quotas(8.0), ENV)  # already there: nothing more
    assert autoscaling.set == [(SLICES, 2), (MATCH, 1)]


def test_an_unreadable_quota_falls_back_to_the_groups_max_size(capsys) -> None:
    sqs = _Sqs({"q/ingest": (0, 0), "q/jobs": (12, 0), "q/finish": (0, 0)})
    autoscaling = _AutoScaling({SLICES: 0, MATCH: 1})
    summary = scaler.run(sqs, autoscaling, _Quotas(None), ENV)
    assert summary["gpu_quota_vcpus"] is None
    assert autoscaling.set == [(SLICES, 10)]
    assert "unreadable" in capsys.readouterr().out


def test_a_missing_group_is_an_error() -> None:
    class NoMatch(_AutoScaling):
        def describe_auto_scaling_groups(self, AutoScalingGroupNames):
            groups = super().describe_auto_scaling_groups(AutoScalingGroupNames)["AutoScalingGroups"]
            return {"AutoScalingGroups": [g for g in groups if g["AutoScalingGroupName"] != MATCH]}

    sqs = _Sqs({"q/ingest": (1, 0), "q/jobs": (0, 0), "q/finish": (0, 0)})
    with pytest.raises(RuntimeError, match=MATCH):
        scaler.run(sqs, NoMatch({SLICES: 0, MATCH: 0}), _Quotas(8.0), ENV)


# --- the template -------------------------------------------------------------------------------


class _CfnLoader(yaml.SafeLoader):
    """Reads CloudFormation's short tags (!Ref, !Sub, ...) as {"Ref": ...}, {"Sub": ...}."""


def _tag(loader: yaml.SafeLoader, suffix: str, node: yaml.Node):
    if isinstance(node, yaml.ScalarNode):
        return {suffix: loader.construct_scalar(node)}
    if isinstance(node, yaml.SequenceNode):
        return {suffix: loader.construct_sequence(node, deep=True)}
    return {suffix: loader.construct_mapping(node, deep=True)}


_CfnLoader.add_multi_constructor("!", _tag)


def _template() -> dict:
    return yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=_CfnLoader)


def _placeholders(text: str) -> set:
    return set(re.findall(r"__[A-Z_]+__", text))


def test_the_groups_start_at_zero_and_never_end_a_busy_machine() -> None:
    resources = _template()["Resources"]
    slices, match = resources["SliceWorkers"], resources["MatchMachine"]
    for group in (slices, match):
        props = group["Properties"]
        assert props["MinSize"] == "0"
        assert "DesiredCapacity" not in props  # a stack update must not reset a match in progress
        assert props["NewInstancesProtectedFromScaleIn"] is True
        assert "UpdatePolicy" not in group  # no rolling replacement of running machines
        assert "MixedInstancesPolicy" not in props  # on demand only
    assert slices["Properties"]["MaxSize"] == {"Ref": "MaxSliceWorkers"}
    assert match["Properties"]["MaxSize"] == "1"  # one ingest: the single writer of each match's state
    assert slices["Properties"]["AutoScalingGroupName"] == ENV["SLICE_GROUP"]
    assert match["Properties"]["AutoScalingGroupName"] == ENV["MATCH_GROUP"]


def test_the_launch_templates_boot_the_pilot_script_in_their_mode() -> None:
    template = _template()
    params, resources = template["Parameters"], template["Resources"]
    assert params["SliceInstanceType"]["Default"] == "g4dn.xlarge"
    assert params["MatchInstanceType"]["Default"] == "r7i.xlarge"
    boot_placeholders = _placeholders((PILOT / "user_data.sh").read_text(encoding="utf-8"))
    for name, mode, group, idle in (
        ("SliceLaunchTemplate", "slice", SLICES, "SliceIdleMinutes"),
        ("MatchLaunchTemplate", "match", MATCH, "MatchIdleMinutes"),
    ):
        data = resources[name]["Properties"]["LaunchTemplateData"]
        assert "InstanceMarketOptions" not in data  # on demand only
        assert data["MetadataOptions"]["HttpTokens"] == "required"
        assert data["InstanceInitiatedShutdownBehavior"] == "terminate"
        boot = data["UserData"]["Fn::Base64"]["Sub"]
        assert boot.index("shutdown -h") < boot.index("aws s3 cp")  # the cost cap comes first
        filled = set(re.findall(r"s#(__[A-Z_]+__)#", boot))
        assert filled == boot_placeholders
        assert f"s#__MODE__#{mode}#" in boot and f"s#__ASG__#{group}#" in boot
        assert "s#__IDLE_MINUTES__#${%s}#" % idle in boot


def test_2_launch_fills_every_placeholder_of_the_boot_script() -> None:
    launch = (PILOT / "2_launch.sh").read_text(encoding="utf-8")
    filled = set(re.findall(r"s#(__[A-Z_]+__)#", launch))
    assert filled == _placeholders((PILOT / "user_data.sh").read_text(encoding="utf-8"))


def test_the_scaler_reads_what_the_template_gives_it() -> None:
    resources = _template()["Resources"]
    function = resources["Scaler"]["Properties"]
    assert function["Handler"] == "scaler.handler" and function["Code"] == "scaler/"
    assert set(function["Environment"]["Variables"]) == set(ENV)
    assert resources["ScalerSchedule"]["Properties"]["ScheduleExpression"] == "rate(1 minute)"


def test_permissions_reach_only_the_two_groups() -> None:
    resources = _template()["Resources"]

    def group_arns(statement):
        return sorted(arn["Sub"].rsplit("/", 1)[1] for arn in statement["Resource"])

    leave = resources["WorkerLeaveGroupPolicy"]["Properties"]["PolicyDocument"]["Statement"]
    assert [s["Action"] for s in leave] == ["autoscaling:TerminateInstanceInAutoScalingGroup"]
    assert group_arns(leave[0]) == [MATCH, SLICES]
    statements = resources["ScalerRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    start = [s for s in statements if s["Action"] == "autoscaling:SetDesiredCapacity"]
    assert len(start) == 1 and group_arns(start[0]) == [MATCH, SLICES]
    actions = {a for s in statements for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
    assert actions == {
        "sqs:GetQueueAttributes",
        "autoscaling:DescribeAutoScalingGroups",
        "servicequotas:GetServiceQuota",
        "autoscaling:SetDesiredCapacity",
    }


def test_the_scalers_code_is_in_the_folder_the_template_packages() -> None:
    assert (TEMPLATE.parent / "scaler" / "scaler.py").is_file()
    assert hasattr(scaler, "handler")


# --- job_worker's idle exit ---------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _IdleSqs:
    """Returns the queued messages in turn, else nothing; each receive is a 20-s long poll."""

    def __init__(self, clock: _Clock, inbox) -> None:
        self.clock, self.inbox, self.receives, self.deleted = clock, list(inbox), 0, []

    def get_queue_attributes(self, QueueUrl, AttributeNames):
        return {"Attributes": {}}

    def receive_message(self, **kwargs):
        self.receives += 1
        self.clock.now += 20
        return {"Messages": [self.inbox.pop(0)]} if self.inbox else {}

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append(ReceiptHandle)

    def change_message_visibility(self, **kwargs):
        pass


def _serve(sqs: _IdleSqs, clock: _Clock, work_root: Path) -> int:
    """A slice worker as user_data.sh starts it: 20-s polls, idle exit after 10 min."""
    return job_worker.run_worker_loop(
        "q", "ap-south-1", work_root, 20, 900, 1, False, sqs=sqs, s3=object(), exit_when_idle_seconds=600, clock=clock
    )


def test_the_worker_exits_once_no_message_has_come_for_the_idle_time(tmp_path) -> None:
    clock = _Clock()
    sqs = _IdleSqs(clock, [])
    rc = _serve(sqs, clock, tmp_path)
    assert rc == 0 and sqs.receives == 30 and clock.now == 600


def test_a_job_restarts_the_idle_time(tmp_path, monkeypatch) -> None:
    clock = _Clock()
    ran = []

    def process(body, sqs, s3, queue_url, work_root):
        clock.now += 1800  # a slice takes half an hour
        ran.append(body)
        return "job-1"

    monkeypatch.setattr(job_worker, "process_message", process)
    sqs = _IdleSqs(clock, [{"ReceiptHandle": "r1", "Body": "{}"}])
    _serve(sqs, clock, tmp_path)
    assert ran == ["{}"] and sqs.deleted == ["r1"]
    assert clock.now == 20 + 1800 + 600  # idle counted from the end of the job, not from the start


def test_the_idle_exit_is_off_by_default() -> None:
    args = job_worker.build_parser().parse_args(["--queue-url", "q"])
    assert args.exit_when_idle_seconds == 0
    args = job_worker.build_parser().parse_args(["--queue-url", "q", "--exit-when-idle-seconds", "600"])
    assert args.exit_when_idle_seconds == 600


# --- autostop.sh's modes for the scaler's machines ----------------------------------------------

FAKE = r'''#!/usr/bin/env python3
"""Fake {name}: logs its arguments; answers from {dir}/<name>.<what> files, one line per call."""
import os, sys
d = os.environ["FAKE_DIR"]
with open(os.path.join(d, "calls"), "a") as f:
    f.write("{name} " + " ".join(sys.argv[1:]) + "\n")
def pop(what, default=""):
    path = os.path.join(d, "{name}." + what)
    if not os.path.exists(path):
        return default
    lines = open(path).read().splitlines()
    if not lines:
        return default
    open(path, "w").write("\n".join(lines[1:]) + ("\n" if lines[1:] else ""))
    return lines[0]
args = sys.argv[1:]
if "{name}" == "aws":
    if args[:2] == ["sqs", "get-queue-attributes"]:
        out = pop("sqs", "0\t0")
        if out == "FAIL":
            sys.exit(255)
        print(out)
    elif args[:2] == ["autoscaling", "terminate-instance-in-auto-scaling-group"]:
        sys.exit(int(pop("terminate", "0")))
    elif args[:2] == ["s3", "cp"]:
        if "-" in args:
            sys.stdin.read()
    elif args[:2] == ["s3", "ls"]:
        sys.exit(int(pop("ls", "1")))
elif "{name}" == "docker":
    if args[:2] == ["inspect", "-f"]:
        out = pop("state", "running 0")
        print(out)
elif "{name}" == "curl":
    print("i-0abc" if "instance-id" in " ".join(args) else "token")
'''


@pytest.fixture()
def fakes(tmp_path):
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    for name in ("aws", "docker", "curl", "shutdown"):
        path = bin_dir / name
        path.write_text(FAKE.replace("{name}", name).replace("{dir}", "FAKE_DIR"))
        path.chmod(0o755)
    (state / "uptime").write_text("3600.00 100.00\n")
    return bin_dir, state


def _autostop(fakes, mode, group="g", idle="3", max_hours="9", queues=("q1", "q2", "q3")):
    bin_dir, state = fakes
    env = dict(os.environ)
    env.update(
        PATH=f"{bin_dir}{os.pathsep}{env['PATH']}",
        FAKE_DIR=str(state),
        AUTOSTOP_INTERVAL_S="0",
        AUTOSTOP_UPTIME_FILE=str(state / "uptime"),
        TMPDIR=str(state),
    )
    args = [mode, "bucket", "ap-south-1", "-", "-", group, idle, max_hours, *queues]
    subprocess.run(["bash", str(PILOT / "autostop.sh"), *args], env=env, check=True, timeout=30)
    return (state / "calls").read_text().splitlines()


def _write(state: Path, name: str, lines) -> None:
    (state / name).write_text("".join(f"{line}\n" for line in lines))


def test_a_slice_worker_leaves_its_group_once_its_worker_exited_by_itself(fakes) -> None:
    _, state = fakes
    _write(state, "docker.state", ["running 0", "restarting 1", "exited 0"])
    calls = _autostop(fakes, "slice", group=SLICES)
    inspects = [c for c in calls if c.startswith("docker inspect -f")]
    assert len(inspects) == 3
    leave = [c for c in calls if "terminate-instance-in-auto-scaling-group" in c]
    assert leave == [
        "aws autoscaling terminate-instance-in-auto-scaling-group --region ap-south-1 --instance-id i-0abc "
        "--should-decrement-desired-capacity"
    ]
    assert not any(c.startswith("shutdown") for c in calls)
    assert any("deploy/pilot-logs/" in c and c.endswith("-autostop.txt") for c in calls)


def test_the_match_machine_waits_for_every_queue_to_stay_empty(fakes) -> None:
    _, state = fakes
    # Check 1: the finish is running. Check 2: all empty. Check 3: a slice is waiting (the count
    # restarts). Checks 4-6: all empty, three in a row.
    rows = ["0\t0", "0\t0", "0\t1"] + ["0\t0"] * 3 + ["0\t0", "1\t0"] + ["0\t0"] * 9
    _write(state, "aws.sqs", rows)
    calls = _autostop(fakes, "match", group=MATCH, idle="3")
    reads = [c for c in calls if "get-queue-attributes" in c]
    assert len(reads) == 3 + 3 + 2 + 9
    assert {c.split("--queue-url ")[1].split()[0] for c in reads} == {"q1", "q2", "q3"}
    assert any("terminate-instance-in-auto-scaling-group" in c for c in calls)


def test_a_queue_that_cannot_be_read_is_not_idle(fakes) -> None:
    _, state = fakes
    _write(state, "aws.sqs", ["FAIL", "0\t0", "0\t0", "0\t0"] + ["0\t0"] * 6)
    calls = _autostop(fakes, "match", group=MATCH, idle="2")
    reads = [c for c in calls if "get-queue-attributes" in c]
    assert len(reads) == 1 + 3 + 3  # the failed check does not count; then two clean checks


def test_the_machine_switches_off_when_it_cannot_leave_its_group(fakes) -> None:
    _, state = fakes
    _write(state, "docker.state", ["exited 0"])
    _write(state, "aws.terminate", ["255"])
    calls = _autostop(fakes, "slice", group=SLICES)
    assert any("terminate-instance-in-auto-scaling-group" in c for c in calls)
    assert calls[-1] == "shutdown -h now"


def test_the_scalers_machines_leave_before_the_hard_cost_cap(fakes) -> None:
    _, state = fakes
    (state / "uptime").write_text(f"{9 * 3600 - 600}.5 1.0\n")
    calls = _autostop(fakes, "slice", group=SLICES)  # its worker is still running
    assert not any(c.startswith("docker inspect -f") for c in calls)
    assert any("terminate-instance-in-auto-scaling-group" in c for c in calls)


def test_a_failed_boot_leaves_at_once_with_its_log(fakes) -> None:
    calls = _autostop(fakes, "boot-failed", group=SLICES)
    assert any(c.startswith("aws s3 cp") and c.split()[-1].endswith("-boot.log") for c in calls)
    assert any("terminate-instance-in-auto-scaling-group" in c for c in calls)


def test_a_machine_started_by_hand_still_watches_its_match(fakes) -> None:
    _, state = fakes
    _write(state, "aws.ls", ["1", "1", "0"])  # finish_queued.json appears at the third check
    calls = _autostop(fakes, "worker", group="", queues=())
    assert len([c for c in calls if c.startswith("aws s3 ls")]) == 3
    assert not any("terminate-instance-in-auto-scaling-group" in c for c in calls)
    assert calls[-1] == "shutdown -h now"
