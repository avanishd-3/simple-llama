#!/bin/sh
#
# Use this script to run the program locally.


set -e # Exit early if any commands fail

# Edit this to change local compilation
(
  cd "$(dirname "$0")" # Ensure compile steps are run within the repository directory
  cargo build --release --target-dir=/tmp/simple-llama --manifest-path Cargo.toml
)

# - Edit this to change how the program runs locally
exec /tmp/simple-llama/release/simple-llama "$@"
