#!/usr/bin/env python3
"""
Auto-Backup Daemon: Periodically executes backup.py in the background
every N minutes to ensure your datasets, checkpoints, and logs are continuously synced.

Usage:
  # Runs background backup every 30 minutes
  python3 backup/auto_backup.py --repo your-username/crawler-backup --interval 30 --private
  nohup python3 backup/auto_backup.py --repo YOUR-USERNAME/crawler-backup --interval 30 --private > /tmp/autobackup.log 2>&1 &
"""

import argparse
import os
import subprocess
import sys
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Background auto-backup daemon.")
    parser.add_argument("--repo", type=str, required=True, help="HuggingFace repo ID (e.g. username/crawler-backup)")
    parser.add_argument("--interval", type=int, default=30, help="Backup interval in minutes (default: 30)")
    parser.add_argument("--private", action="store_true", help="Set repository to private")
    args = parser.parse_args()

    repo_id = args.repo
    interval_sec = max(60, args.interval * 60)
    private_flag = "--private" if args.private else ""

    backup_script = os.path.join(os.path.dirname(__file__), "backup.py")

    print("=" * 70)
    print(f"🔄 Starting Background Auto-Backup Daemon")
    print(f"   Repository: {repo_id}")
    print(f"   Interval: Every {args.interval} minutes")
    print("=" * 70)

    while True:
        print(f"\n⏰ [{time.strftime('%Y-%m-%d %H:%M:%S')}] Triggering periodic backup...")
        cmd = f"python3 {backup_script} --repo {repo_id} {private_flag}"
        subprocess.run(cmd, shell=True)
        print(f"\n💤 Next auto-backup scheduled in {args.interval} minutes. Sleeping...")
        time.sleep(interval_sec)


if __name__ == "__main__":
    main()
