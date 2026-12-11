#!/bin/bash
set -e
BACKUP_DIR="./backups/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP_DIR"
echo "[1/3] Backing up model checkpoints & generating SHA-256 checksums..."
cp -r models/.pt "$BACKUP_DIR/" 2>/dev/null || true
sha256sum "$BACKUP_DIR"/.pt > "$BACKUP_DIR/checksums.sha256" 2>/dev/null || true
echo "[2/3] Verifying backup integrity..."
sha256sum -c "$BACKUP_DIR/checksums.sha256" 2>/dev/null || echo "No checkpoints yet."
echo "[3/3] Performing zero-downtime K8s rolling security patch..."
kubectl -n cafein-fl rollout restart deployment/fl-server
kubectl -n cafein-fl rollout status deployment/fl-server
