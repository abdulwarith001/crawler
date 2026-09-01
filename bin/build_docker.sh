#!/usr/bin/env bash
# ==============================================================================
# Build and Publish Production GPU Docker Container
# ==============================================================================
# Usage:
#   ./bin/build_docker.sh <dockerhub_username_or_registry> [tag]
# Example:
#   ./bin/build_docker.sh abdulwarith001/crawler-train latest
# ==============================================================================

set -euo pipefail

IMAGE_NAME="${1:-abdulwarith001/crawler-train}"
TAG="${2:-latest}"
FULL_IMAGE="${IMAGE_NAME}:${TAG}"

echo "======================================================================"
echo "🐳 BUILDING PRODUCTION GPU DOCKER CONTAINER: ${FULL_IMAGE}"
echo "======================================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

docker build -t "${FULL_IMAGE}" -f Dockerfile .

echo -e "\n======================================================================"
echo "🚀 PUSHING TO REGISTRY: ${FULL_IMAGE}"
echo "======================================================================"
docker push "${FULL_IMAGE}"

echo -e "\n======================================================================"
echo "✅ DOCKER CONTAINER DEPLOYED SUCCESSFULLY!"
echo "   RunPod Template Image: ${FULL_IMAGE}"
echo "======================================================================\n"
