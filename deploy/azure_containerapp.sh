#!/usr/bin/env bash
# Deploy (or update) the web demo on Azure Container Apps. Run in Azure Cloud Shell (Bash):
#   git clone https://github.com/abhirajgm1924-sys/trial-match-agent.git && cd trial-match-agent
#   bash deploy/azure_containerapp.sh            # first deploy, image tag "latest"
#   bash deploy/azure_containerapp.sh <git-sha>  # later: roll out a specific build
# Scales to zero when idle, so it costs (almost) nothing while nobody uses it.
set -euo pipefail

RG=rg-trialmatch-dev
LOCATION=germanywestcentral          # allowed by the student subscription's region policy
ENV_NAME=trialmatch-env
APP=trialmatch
IMAGE=ghcr.io/abhirajgm1924-sys/trial-match-agent:${1:-latest}

az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

if ! az containerapp env show -n "$ENV_NAME" -g "$RG" >/dev/null 2>&1; then
  echo "Creating Container Apps environment (takes a few minutes) ..."
  az containerapp env create -n "$ENV_NAME" -g "$RG" -l "$LOCATION" --only-show-errors
fi

if az containerapp show -n "$APP" -g "$RG" >/dev/null 2>&1; then
  echo "Updating $APP to $IMAGE ..."
  az containerapp update -n "$APP" -g "$RG" --image "$IMAGE" --only-show-errors >/dev/null
else
  read -rsp "Gemini API key (typing is hidden, stored as an Azure secret): " GEMINI_KEY; echo
  az containerapp create -n "$APP" -g "$RG" --environment "$ENV_NAME" \
    --image "$IMAGE" --target-port 8000 --ingress external \
    --min-replicas 0 --max-replicas 1 --cpu 0.5 --memory 1.0Gi \
    --secrets gemini-key="$GEMINI_KEY" \
    --env-vars GEMINI_API_KEY=secretref:gemini-key CHAT_MODEL=gemini-3.5-flash-lite \
               MAX_REQUESTS_PER_DAY=60 MAX_REQUESTS_PER_VISITOR=5 \
    --only-show-errors >/dev/null
fi

URL=$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)
echo "Live at: https://$URL"
