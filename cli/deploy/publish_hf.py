#!/usr/bin/env python3
"""
Nylon V1 Model Publisher for Hugging Face Model Hub.

Creates repository on Hugging Face Model Hub and uploads the exported model directory.

Usage:
  python3 -m cli.deploy.publish_hf --model-dir output/deploy/nylon-v1 --repo abdulwarith/nylon-v1-dpo --public
"""

import argparse
import os
import sys
from typing import Optional


def publish_to_hf(
    model_dir: str,
    repo_id: str,
    private: bool = False,
    token: Optional[str] = None,
) -> bool:
    """Uploads model directory to Hugging Face Model Hub."""
    if not os.path.exists(model_dir):
        print(f"❌ Error: Model directory '{model_dir}' does not exist.")
        return False

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        print("❌ Error: 'huggingface_hub' is required. Run: pip install huggingface_hub")
        return False

    hf_token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=hf_token)

    print("=" * 75)
    print(" 🚀 HUGGING FACE MODEL HUB PUBLISHER")
    print("=" * 75)
    print(f"Model Directory : {model_dir}")
    print(f"Target Repo     : {repo_id}")
    print(f"Visibility      : {'Private' if private else 'Public'}")

    try:
        # 1. Create model repository if it doesn't exist
        print(f"\n📦 [1/2] Creating/verifying repository '{repo_id}'...")
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        print(f"✅ Repository ready at: https://huggingface.co/{repo_id}")

        # 2. Upload complete folder
        print(f"\n🚀 [2/2] Uploading model artifacts and web chat widget to '{repo_id}'...")
        api.upload_folder(
            folder_path=model_dir,
            repo_id=repo_id,
            repo_type="model",
        )
        print(f"\n🎉 [Publish Complete] Nylon V1 is LIVE on Hugging Face!")
        print(f"🔗 URL: https://huggingface.co/{repo_id}")
        return True

    except Exception as e:
        print(f"\n❌ [Publish Error] Failed to publish model to Hugging Face: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Publish Nylon V1 model to Hugging Face Model Hub")
    parser.add_argument("--model-dir", type=str, default="output/deploy/nylon-v1", help="Path to exported model folder")
    parser.add_argument("--repo", "-r", type=str, required=True, help="Hugging Face Model Repo ID (e.g. username/nylon-v1)")
    parser.add_argument("--private", action="store_true", default=False, help="Set repository to private")
    parser.add_argument("--public", action="store_true", default=False, help="Set repository to public")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face User Access Token")

    args = parser.parse_args()
    is_private = True if args.private else False
    if args.public:
        is_private = False

    success = publish_to_hf(
        model_dir=args.model_dir,
        repo_id=args.repo,
        private=is_private,
        token=args.token,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
