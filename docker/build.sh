#!/usr/bin/env bash
# Build the Docker image "query2uncertainty".
cd "$(dirname "${BASH_SOURCE[0]}")" && docker build -f Dockerfile -t query2uncertainty .
