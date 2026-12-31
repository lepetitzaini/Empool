#!/bin/bash
# Keep the original REDDIT flags, array indices and output directories.
exec bash "$(dirname "$0")/submit_tu_graph.sh" reddit "$@"
