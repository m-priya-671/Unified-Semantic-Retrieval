import os
import sys
import time
import shutil
import psutil
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Safe UTF-8 stdout on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.utils.logger import logger

REPORTS_DIR = PROJECT_ROOT / "reports"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"

def close_playwright_processes():
    """Terminates lingering Playwright / Chromium process instances."""
    count = 0
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            name = proc.info['name'].lower()
            if 'chrome' in name or 'chromium' in name or 'playwright' in name:
                # Only kill headless chromium spawned by Playwright
                cmdline = proc.cmdline()
                if any('playwright' in arg.lower() or 'chrome-headless-shell' in arg.lower() for arg in cmdline):
                    proc.kill()
                    count += 1
        except Exception:
            pass
    if count > 0:
        logger.info(f"Cleaned up {count} Playwright/Chromium processes.")

def remove_temp_files():
    """Removes temporary preprocessed images and scratch artifacts."""
    count = 0
    if UPLOADS_DIR.exists():
        for temp_file in UPLOADS_DIR.glob("temp_preprocessed_*"):
            try:
                temp_file.unlink()
                count += 1
            except Exception:
                pass
                
    scratch_dir = PROJECT_ROOT / "scratch"
    if scratch_dir.exists():
        for scratch_file in scratch_dir.glob("temp_*"):
            try:
                scratch_file.unlink()
                count += 1
            except Exception:
                pass
                
    if count > 0:
        logger.info(f"Removed {count} temporary files.")

def archive_reports():
    """Archives existing reports folder into reports/archives/archive_YYYYMMDD_HHMMSS/."""
    archives_dir = REPORTS_DIR / "archives"
    archives_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    target_archive = archives_dir / f"archive_{timestamp}"
    target_archive.mkdir(parents=True, exist_ok=True)
    
    archived_items = 0
    for item in REPORTS_DIR.glob("*"):
        if item.name == "archives":
            continue
        try:
            if item.is_file():
                shutil.copy2(item, target_archive / item.name)
                archived_items += 1
            elif item.is_dir():
                shutil.copytree(item, target_archive / item.name, dirs_exist_ok=True)
                archived_items += 1
        except Exception as e:
            logger.warning(f"Could not archive {item.name}: {str(e)}")
            
    if archived_items > 0:
        print(f"📦 Archived {archived_items} report artifacts to: {target_archive}")

def cleanup(archive: bool = False):
    """Executes complete cleanup routine.
    
    Args:
        archive: Set True to archive previous reports.
    """
    print("=" * 70)
    print("🧹 DEVELOPER TOOLKIT CLEANUP ROUTINE")
    print("=" * 70)

    if archive:
        archive_reports()

    close_playwright_processes()
    remove_temp_files()

    print("✅ Cleanup completed successfully.")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Developer Toolkit Cleanup Routine")
    parser.add_argument("--archive", action="store_true", help="Archive previous reports directory")
    args = parser.parse_args()

    cleanup(archive=args.archive)
