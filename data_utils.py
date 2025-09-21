import shutil
from pathlib import Path
"""
Put together data (.mp3 audio & .csv pitch contour) by player_id, 
with sub-directories named after player_id and put into another directory.
"""

def copy_files_pathlib(start_path, prefix, extension, target_subfolder):
    # Ensure the start_path and target_subfolder are Path objects
    start_path = Path(start_path)
    # Construct the correct target folder path, here target_subfolder should be relative to the parent directory of start_path
    target_subfolder = Path(target_subfolder)
    target_subfolder.mkdir(parents=True, exist_ok=True)  # Ensure the target folder exists

    count = 0  # Initialize a counter for copied files
    for file_path in start_path.rglob(f"{prefix}*.{extension}"):
        target_path = target_subfolder / file_path.name
        # Check if the source and target files are the same, to avoid copying to the same location
        if file_path.resolve() == target_path.resolve():
            print(f"Skipped: {file_path} (source and target are the same)")
            continue
        shutil.copy(file_path, target_path)
        #print(f"Copied: {file_path} to {target_path}")
        count += 1
    return count


if __name__ == '__main__':
    # Example usage with pathlib
    start_path_mp3 = Path("../ViolinEtudes-zenodo/original")  # Update this to your specific start path
    start_path_csv = Path("../finetuned_instrument_model_100_005")

    # Subdirectory names for organizing mp3 and csv files
    mp3_directory = start_path_mp3.parent / "mp3_by_player"  # Update this to your specific destination path
    csv_directory = start_path_mp3.parent / "csv_finetuned_by_player"  # Update this to your specific destination path

    total_mp3 = 0
    total_csv = 0

    for i in range(1, 22): # For each prefix of "01" to "21"
        prefix = f"{i:02}"

        # Construct target subfolders for mp3 and csv files
        target_subfolder_mp3 = mp3_directory / f"{prefix}mp3"
        target_subfolder_csv = csv_directory / f"{prefix}csv.finetuned"

        # Copy mp3 files to their target subfolder
        count_mp3 = copy_files_pathlib(start_path_mp3, prefix, "mp3", target_subfolder_mp3)

        # Copy csv files to their target subfolder
        count_csv = copy_files_pathlib(start_path_csv, prefix, "csv", target_subfolder_csv)

        total_mp3 += count_mp3
        total_csv += count_csv

        # Print the total number of copied mp3 and csv files for each prefix
        print(f"Player {prefix}: {count_mp3} mp3 files and {count_csv} csv files copied.")

    # Print the total number of copied mp3 and csv files across all prefixes
    print(f"Total: {total_mp3} mp3 files and {total_csv} csv files copied.")

    # start_path = "../ViolinEtudes/resynth"  # the resynth f0 eliminated the bad estimates, making the loudness to 0, so we don't use
