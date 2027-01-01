#!/bin/bash
# Reuse the eight-method array launcher with seed-major task indices.
exec bash "$(dirname "$0")/submit_tu_graph.sh" peptides-func "$@"
