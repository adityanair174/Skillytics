# Shared settings for the one-T4 AWS pilot (sourced by the other scripts).
export AWS_REGION=ap-south-1
export AWS_DEFAULT_REGION=ap-south-1
export STACK=skillytics-ground
export BUCKET=skillytics-data-202059356538-aps1
export GROUND_ID=prokick-qf               # the QF-era Pro Kick pose (QF-1 was recorded in it)
export RIG_GROUND_ID=prokick              # the real rig's upload-only user, for later
export ROLE=skillytics-gpu-worker
export INSTANCE_TYPE=g4dn.xlarge          # one T4, 4 vCPUs (the GPU quota is 8: two at once)
export FINISH_INSTANCE_TYPE=r7i.xlarge    # the finish: 4 vCPUs, 32 GiB, no GPU (standard quota: 64 vCPUs)
export MATCH=${MATCH:-2025-07-05_17-40-25_qf2}  # the match the machines watch to switch off (QF-1 was 2025-07-05_16-52-17_qf1)
export MAX_HOURS=9                        # the machine switches itself off after this, whatever happens
export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
export MODELS=${MODELS:-/Users/adityanair/Dev/skillytics/models}
export PILOT=${PILOT:-/Users/adityanair/Dev/skillytics/output/aws_pilot}
stack_output() { aws cloudformation describe-stacks --stack-name "$STACK" --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
