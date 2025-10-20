from huggingface_hub import snapshot_download
import time

def download_model_with_retry(model_name, max_retries=3):
    for attempt in range(max_retries):
        try:
            print(f"Downloading {model_name} (attempt {attempt + 1}/{max_retries})...")
            snapshot_download(repo_id=model_name, resume_download=True)
            print(f"✅ Successfully downloaded {model_name}")
            return True
        except Exception as e:
            print(f"⚠️ Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"Waiting {wait_time} seconds before retrying...")
                time.sleep(wait_time)
    return False


download_model_with_retry("Salesforce/blip-image-captioning-base")