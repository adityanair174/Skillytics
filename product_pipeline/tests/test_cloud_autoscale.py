"""The machines that start themselves (deploy/aws/autoscale), checked offline: the scaler's rules, the
compute template, the worker image built once per code version, job_worker's idle exit, and
autostop.sh's slice and match modes and the boot's pull-or-build step (fake aws and docker)."""

from __future__ import annotations

import hashlib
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
    assert _targets(ingest=Queue(visible=6), quota=40.0) == {SLICES: 2, MATCH: 1}
    assert _targets(ingest=Queue(visible=60), quota=48.0) == {SLICES: 10, MATCH: 1}
    assert _targets(ingest=Queue(visible=30), quota=8.0) == {SLICES: 2, MATCH: 1}


def test_a_match_uploaded_at_once_starts_t4s_for_its_slices_not_its_events() -> None:
    # 2026-11-24: a 5-minute recorded match (10 sidecars and its manifest) landed in 90 s and started
    # 10 T4s for its 5 slices. About five events make a slice.
    assert scaler.UPLOAD_EVENTS_PER_SLICE == 5
    assert _targets(ingest=Queue(visible=11), quota=48.0) == {SLICES: 3, MATCH: 1}
    # Once the ingest has queued the slices, they count one each.
    assert _targets(jobs=Queue(visible=5), quota=48.0) == {SLICES: 5, MATCH: 1}
    # A whole QF-sized match (24 one-minute segments a camera): 49 events, 15 slices.
    assert _targets(ingest=Queue(visible=49), quota=48.0) == {SLICES: 10, MATCH: 1}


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
    assert summary["raised"] == [{"group": SLICES, "from": 0, "to": 1}, {"group": MATCH, "from": 0, "to": 1}]
    assert json.loads(capsys.readouterr().out.strip())["dry_run"] is True

    scaler.run(sqs, autoscaling, _Quotas(8.0), ENV)
    assert autoscaling.set == [(SLICES, 1), (MATCH, 1)]
    scaler.run(sqs, autoscaling, _Quotas(8.0), ENV)  # already there: nothing more
    assert autoscaling.set == [(SLICES, 1), (MATCH, 1)]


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


# --- the worker image, built once per code version ---------------------------------------------

DOCKERFILE = REPO / "deploy" / "gpu" / "Dockerfile"


def _buildspec() -> dict:
    source = _template()["Resources"]["ImageBuild"]["Properties"]["Source"]
    assert source["Type"] == "NO_SOURCE"
    return yaml.safe_load(source["BuildSpec"])


def _build_command(prefix: str) -> str:
    (command,) = [c for c in _buildspec()["phases"]["build"]["commands"] if c.startswith(prefix)]
    return command


def _env(name: str) -> str:
    (line,) = [
        line
        for line in (PILOT / "env.sh").read_text(encoding="utf-8").splitlines()
        if line.startswith(f"export {name}=")
    ]
    return line.split("=", 1)[1].split()[0]


def test_one_repository_keeps_the_last_code_versions_and_one_build_project_fills_it() -> None:
    resources = _template()["Resources"]
    repo = resources["ImageRepository"]["Properties"]
    assert repo["RepositoryName"] == _env("IMAGE_REPO") == "skillytics-gpu"  # not the older skillytics-worker
    (rule,) = json.loads(repo["LifecyclePolicy"]["LifecyclePolicyText"])["rules"]
    assert rule["selection"]["tagPrefixList"] == ["code-"]  # the base image copy (base-...) is kept
    assert rule["selection"]["countType"] == "imageCountMoreThan" and rule["selection"]["countNumber"] == 5
    build = resources["ImageBuild"]["Properties"]
    assert build["Name"] == _env("IMAGE_BUILD")
    assert build["ConcurrentBuildLimit"] == 1  # two builds would race to move latest
    environment = build["Environment"]
    assert environment["PrivilegedMode"] is True and environment["ComputeType"] == "BUILD_GENERAL1_MEDIUM"
    assert {v["Name"]: v["Value"] for v in environment["EnvironmentVariables"]} == {
        "BUCKET": {"Ref": "BucketName"},
        "REPOSITORY_URI": {"GetAtt": "ImageRepository.RepositoryUri"},
    }
    spec = _buildspec()
    assert spec["version"] == 0.2 and spec["env"]["shell"] == "bash"  # one shell: TAG and BASE carry over


def test_the_build_starts_from_its_copy_of_the_dockerfiles_base_and_builds_what_setup_uploads(tmp_path) -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8").splitlines()
    first_from = next(i for i, line in enumerate(dockerfile) if line.startswith("FROM "))
    assert dockerfile[first_from] == "FROM ${BASE_IMAGE}"
    assert dockerfile[first_from - 1] == "ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"
    # The build's own command, run where it runs: next to the unpacked code/.
    (tmp_path / "code" / "deploy" / "gpu").mkdir(parents=True)
    (tmp_path / "code" / "deploy" / "gpu" / "Dockerfile").write_text(DOCKERFILE.read_text(encoding="utf-8"))
    out = subprocess.run(
        ["bash", "-c", _build_command("BASE=") + ' && echo "$BASE $MIRROR"'],
        cwd=tmp_path,
        env={**os.environ, "REPOSITORY_URI": "1.dkr.ecr.r.amazonaws.com/skillytics-gpu"},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.split()
    assert out == [
        "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime",
        "1.dkr.ecr.r.amazonaws.com/skillytics-gpu:base-2.8.0-cuda12.8-cudnn9-runtime",
    ]
    build = _build_command("DOCKER_BUILDKIT=1 docker build")
    assert '--build-arg BASE_IMAGE="$MIRROR"' in build and '--cache-from "$REPOSITORY_URI:latest"' in build
    assert build.endswith(
        '-f code/deploy/gpu/Dockerfile -t "$REPOSITORY_URI:$TAG" -t "$REPOSITORY_URI:latest" code/product_pipeline'
    )
    # 1_setup.sh's tarball holds exactly the build's Dockerfile and context.
    setup = (PILOT / "1_setup.sh").read_text(encoding="utf-8")
    assert 'git archive --format=tar.gz -o "$PILOT/code.tar.gz" HEAD product_pipeline deploy/gpu )' in setup
    # The build stops when the tarball in S3 is not the one 1_setup.sh hashed.
    assert _build_command("if ").startswith('if [ -n "${IMAGE_TAG:-}" ] && [ "$IMAGE_TAG" != "$TAG" ]')
    assert 'name=IMAGE_TAG,value="$TAG"' in setup


def test_setup_builds_the_image_after_the_stack_and_before_turning_the_scaler_on() -> None:
    setup = (PILOT / "1_setup.sh").read_text(encoding="utf-8")
    deploy = setup.index('aws cloudformation deploy --stack-name "$COMPUTE_STACK"')
    skip = setup.index('aws ecr describe-images --repository-name "$IMAGE_REPO" --image-ids imageTag="$TAG"')
    start = setup.index('aws codebuild start-build --project-name "$IMAGE_BUILD"')
    assert deploy < skip < start < setup.index('aws events enable-rule --name "$SCALER"')


def test_the_machines_may_only_pull_and_the_build_only_push_to_the_one_repository() -> None:
    resources = _template()["Resources"]
    repo_arn = {"GetAtt": "ImageRepository.Arn"}

    def by_resource(statements):
        out = {}
        for s in statements:
            actions = [s["Action"]] if isinstance(s["Action"], str) else s["Action"]
            key = json.dumps(s["Resource"], sort_keys=True)
            out.setdefault(key, set()).update(actions)
        return out

    pull = resources["WorkerPullImagePolicy"]["Properties"]
    assert pull["Roles"] == [{"Ref": "WorkerRoleName"}]
    assert by_resource(pull["PolicyDocument"]["Statement"]) == {
        json.dumps("*"): {"ecr:GetAuthorizationToken"},
        json.dumps(repo_arn, sort_keys=True): {
            "ecr:BatchCheckLayerAvailability",
            "ecr:BatchGetImage",
            "ecr:GetDownloadUrlForLayer",
        },
    }
    role = resources["ImageBuildRole"]["Properties"]
    assert role["AssumeRolePolicyDocument"]["Statement"][0]["Principal"] == {"Service": "codebuild.amazonaws.com"}
    statements = role["Policies"][0]["PolicyDocument"]["Statement"]
    granted = by_resource(statements)
    assert granted.pop(json.dumps("*")) == {"ecr:GetAuthorizationToken"}
    code = json.dumps({"Sub": "arn:${AWS::Partition}:s3:::${BucketName}/deploy/code.tar.gz"}, sort_keys=True)
    assert granted.pop(code) == {"s3:GetObject"}
    assert granted.pop(json.dumps({"GetAtt": "ImageBuildLogs.Arn"}, sort_keys=True)) == {
        "logs:CreateLogStream",
        "logs:PutLogEvents",
    }
    push = granted.pop(json.dumps(repo_arn, sort_keys=True))
    assert {"ecr:PutImage", "ecr:CompleteLayerUpload", "ecr:BatchGetImage"} <= push
    assert all(a.startswith("ecr:") and "Delete" not in a for a in push)
    assert granted == {}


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
    elif args[:2] == ["sts", "get-caller-identity"]:
        print("123456789012")
    elif args[:2] == ["ecr", "get-login-password"]:
        code = int(pop("login", "0"))
        if code:
            sys.exit(code)
        print("password")
elif "{name}" == "docker":
    if args[:2] == ["inspect", "-f"]:
        out = pop("state", "running 0")
        print(out)
    elif args[:1] == ["login"]:
        sys.stdin.read()
    elif args[:1] in (["pull"], ["build"]):
        sys.exit(int(pop(args[0], "0")))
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
    assert any(c.startswith("aws s3 cp") and c.endswith("-boot.log") for c in calls)  # its boot, timed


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


# --- the boot pulls the image built from its code, or builds it --------------------------------


def _code(tmp_path: Path) -> tuple[Path, str]:
    code = tmp_path / "code.tar.gz"
    code.write_bytes(b"the code")
    return code, "code-" + hashlib.sha256(b"the code").hexdigest()[:16]


def _boot_image_step(fakes, code: Path) -> list:
    """Runs user_data.sh's image step (pull_image and the line that calls it) with the fakes, under the
    boot's own shell options and an ERR trap like the one that takes a failed boot out of its group."""
    bin_dir, state = fakes
    boot = (PILOT / "user_data.sh").read_text(encoding="utf-8")
    step = re.search(r"^pull_image\(\) \{.*?^\}\n^pull_image .*$", boot, re.M | re.S).group(0)
    assert step.count("/opt/skillytics/code.tar.gz") == 1
    script = "\n".join(
        [
            "set -euxo pipefail",
            "REGION=ap-south-1",
            "trap 'echo TRAPPED >> \"$FAKE_DIR/calls\"' ERR",
            step.replace("/opt/skillytics/code.tar.gz", str(code)),
        ]
    )
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_DIR": str(state)}
    subprocess.run(["bash", "-c", script], env=env, timeout=30)
    return (state / "calls").read_text().splitlines()


def test_a_machine_pulls_the_image_built_from_its_code(fakes, tmp_path) -> None:
    code, tag = _code(tmp_path)
    calls = _boot_image_step(fakes, code)
    image = f"123456789012.dkr.ecr.ap-south-1.amazonaws.com/skillytics-gpu:{tag}"
    assert [c for c in calls if c.startswith("docker ")] == [
        "docker login --username AWS --password-stdin 123456789012.dkr.ecr.ap-south-1.amazonaws.com",
        f"docker pull {image}",
        f"docker tag {image} skillytics-gpu",
    ]
    assert "TRAPPED" not in calls


@pytest.mark.parametrize("failing", ["aws.login", "docker.pull"])
def test_a_machine_builds_the_image_when_it_cannot_pull_one(fakes, tmp_path, failing) -> None:
    _, state = fakes
    _write(state, failing, ["1"])  # no repository or permission yet, or no image for this code
    code, _ = _code(tmp_path)
    calls = _boot_image_step(fakes, code)
    assert calls[-1] == "docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline"
    assert not any(c.startswith("docker tag") for c in calls)
    assert "TRAPPED" not in calls  # falling back is not a failed boot


def test_a_build_that_fails_after_a_failed_pull_is_a_failed_boot(fakes, tmp_path) -> None:
    _, state = fakes
    _write(state, "docker.pull", ["1"])
    _write(state, "docker.build", ["1"])
    code, _ = _code(tmp_path)
    assert _boot_image_step(fakes, code)[-1] == "TRAPPED"


def test_the_build_setup_status_and_the_machines_tag_the_same_code_alike(fakes, tmp_path) -> None:
    code, tag = _code(tmp_path)
    run = dict(cwd=tmp_path, env={**os.environ, "PILOT": str(tmp_path)}, capture_output=True, text=True, check=True)
    tags = [subprocess.run(["bash", "-c", _build_command("TAG=") + '; echo "$TAG"'], **run).stdout.strip()]
    for script in ("1_setup.sh", "status.sh"):
        line = next(x for x in (PILOT / script).read_text(encoding="utf-8").splitlines() if x.startswith("TAG=code-"))
        tags.append(subprocess.run(["bash", "-c", line + '; echo "$TAG"'], **run).stdout.strip())
    pull = next(c for c in _boot_image_step(fakes, code) if c.startswith("docker pull "))
    tags.append(pull.rsplit(":", 1)[1])
    assert tags == [tag] * 4


def _publish_ground_snippet() -> str:
    """1_setup.sh's ground-publishing block: the settings, the proposer switch and publish_ground()."""
    lines = (PILOT / "1_setup.sh").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("SETTINGS_JSON="))
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    return "\n".join(lines[start : end + 1])


def _published_settings(
    tmp_path: Path, ball_proposer: str | None, with_weights: bool = True, ball_tracker_v3: str | None = "none"
):
    """The profiles 1_setup.sh would publish. ``ball_tracker_v3`` is BALL_TRACKER_V3 (``None``: the script's default,
    both pilot grounds on V3); the proposer tests set ``none`` so they see V2 grounds."""
    models, pilot = tmp_path / "models", tmp_path / "pilot"
    models.mkdir(exist_ok=True)
    pilot.mkdir(exist_ok=True)
    if with_weights:
        (models / "ball-proposer-v2.pt").write_bytes(b"stub")
    fake_python = tmp_path / "python"  # prints the --settings-json it is given, as publish-ground's output
    fake_python.write_text(
        '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = --settings-json ] && { echo "$2"; exit 0; }; shift; done\nexit 1\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = {**os.environ, "PYTHON": str(fake_python), "MODELS": str(models), "PILOT": str(pilot)}
    env.update(REPO=str(REPO), BUCKET="b", AWS_REGION="ap-south-1")
    env.pop("BALL_PROPOSER", None)
    env.pop("BALL_TRACKER_V3", None)
    if ball_proposer is not None:
        env["BALL_PROPOSER"] = ball_proposer
    if ball_tracker_v3 is not None:
        env["BALL_TRACKER_V3"] = ball_tracker_v3
    env.setdefault("RIG_GROUND_ID", "prokick")
    script = _publish_ground_snippet() + "\npublish_ground prokick rig.yaml\npublish_ground prokick-qf qf.yaml\n"
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    if result.returncode != 0:
        return None, result
    settings = {g: json.loads((pilot / f"ground_profile_{g}.json").read_text()) for g in ("prokick", "prokick-qf")}
    return settings, result


def test_the_ball_proposer_is_off_unless_1_setup_names_its_ground(tmp_path: Path) -> None:
    settings, _ = _published_settings(tmp_path, None)
    assert all("ball_proposer" not in s and "ball_config" not in s for s in settings.values())
    assert settings["prokick"]["ball_weights"] == "/models/ball-rfdetr-base-phase2i.pth"

    settings, result = _published_settings(tmp_path, "prokick-qf")
    assert "prokick-qf: ball proposer ON" in result.stdout
    assert "ball_proposer" not in settings["prokick"]  # the real rig stays as it was
    replay = settings["prokick-qf"]
    assert replay["ball_proposer"] == "/models/ball-proposer-v2.pt"
    # The worker image copies product_pipeline/configs to /app/configs (deploy/gpu/Dockerfile).
    config_name = replay["ball_config"].removeprefix("/app/configs/")
    config = json.loads((REPO / "product_pipeline" / "configs" / config_name).read_text(encoding="utf-8"))
    assert config["proposer_enabled"] is True
    assert {k: v for k, v in replay.items() if not k.startswith("ball_")} == {
        k: v for k, v in settings["prokick"].items() if not k.startswith("ball_")
    }
    assert "COPY configs ./configs" in (REPO / "deploy" / "gpu" / "Dockerfile").read_text(encoding="utf-8")


def test_1_setup_refuses_the_ball_proposer_without_its_weights(tmp_path: Path) -> None:
    settings, result = _published_settings(tmp_path, "prokick", with_weights=False)
    assert settings is None and "ball-proposer-v2.pt is missing" in result.stderr


def test_both_pilot_grounds_run_ball_tracker_v3_by_default(tmp_path: Path) -> None:
    """ADR-0012: the owner's decision of 18 Dec 2026. V3 with the proposer weights and the product ball config; the
    stuck retry stays on; nothing else in the profile changes."""
    v2, _ = _published_settings(tmp_path, None)
    settings, result = _published_settings(tmp_path, None, ball_tracker_v3=None)
    for ground in ("prokick", "prokick-qf"):
        assert f"{ground}: ball tracker V3" in result.stdout
        assert settings[ground]["ball_tracker"] == "v3"
        assert settings[ground]["ball_proposer"] == "/models/ball-proposer-v2.pt"
        assert "ball_config" not in settings[ground]  # the product config, as in the whole-match check
        assert settings[ground]["ball_stuck_retry"] == "on"
        extra = {k: v for k, v in settings[ground].items() if k not in v2[ground]}
        assert extra == {"ball_tracker": "v3", "ball_proposer": "/models/ball-proposer-v2.pt"}
    assert all("ball_tracker" not in s for s in v2.values())  # BALL_TRACKER_V3=none: V2, as before


def test_1_setup_refuses_v3_without_the_proposer_weights_or_with_the_v2_proposer(tmp_path: Path) -> None:
    settings, result = _published_settings(tmp_path, None, with_weights=False, ball_tracker_v3="prokick")
    assert settings is None and "ball-proposer-v2.pt is missing" in result.stderr
    (tmp_path / "both").mkdir()
    settings, result = _published_settings(tmp_path / "both", "prokick-qf", ball_tracker_v3="prokick-qf")
    assert settings is None and "named in both BALL_TRACKER_V3 and BALL_PROPOSER" in result.stderr
