#!/usr/bin/env bash
# Install RoamGPU agent skills for Gemini (Antigravity), Claude Code, and Codex.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILLS=("roamgpu" "roamgpu-register-worker")
TARGETS=(
    "$HOME/.gemini/skills"
    "$HOME/.claude/skills"
    "$HOME/.codex/skills"
)

for target in "${TARGETS[@]}"; do
    mkdir -p "$target"
    for skill in "${SKILLS[@]}"; do
        ln -sfn "$REPO_DIR/skills/$skill" "$target/$skill"
        echo "Linked $skill -> $target/$skill"
    done
done
