#!/usr/bin/env bash
# Make sure the serving environment aiops-serve:1 exists and its image is built.
# ACR Tasks are blocked in this subscription, so the image is built once by a small
# job on cpu-cluster (jobs/build-serve-env.yml); the env is then tagged image_built=true
# and later runs skip the build. Deployments reuse the cached image.
set -euo pipefail
NAME=aiops-serve
VERSION=1

if ! az ml environment show -n "$NAME" -v "$VERSION" -o none 2>/dev/null; then
  echo "Creating environment $NAME:$VERSION"
  az ml environment create -f endpoints/env/aiops-serve.yml -o none
fi

BUILT=$(az ml environment show -n "$NAME" -v "$VERSION" --query "tags.image_built" -o tsv 2>/dev/null || true)
if [ "$BUILT" = "true" ]; then
  echo "$NAME:$VERSION image already built"
  exit 0
fi

echo "Building the $NAME:$VERSION image on cpu-cluster (first time only, about 15 min)"
JOB=$(az ml job create -f jobs/build-serve-env.yml --query name -o tsv)
bash "$(dirname "$0")/wait_job.sh" "$JOB" 60
if ! az ml environment update -n "$NAME" -v "$VERSION" --set tags.image_built=true -o none; then
  echo "::warning::could not tag $NAME:$VERSION; the next run repeats the (cached, quick) build job"
fi
