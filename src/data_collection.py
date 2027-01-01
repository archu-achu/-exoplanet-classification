import lightkurve as lk
import os

def download_light_curve(target_id):

    print(f"Downloading Kepler data for {target_id}")

    search_result = lk.search_lightcurve(
        f"KIC {target_id}",
        mission="Kepler"
    )

    if len(search_result) == 0:
        print("No light curve found.")
        return None

    print(f"Found {len(search_result)} files.")

    light_curves = search_result.download_all()

    if light_curves is None or len(light_curves) == 0:
        print("Download failed.")
        return None

    combined_lc = light_curves.stitch()

    combined_lc = combined_lc.remove_nans()

    os.makedirs("data/raw", exist_ok=True)

    combined_lc.to_fits(
        "data/raw/kepler_757076.fits",
        overwrite=True
    )

    print("Light curve downloaded and saved successfully!")

    return combined_lc


if __name__ == "__main__":

    target_id = 757076

    lc = download_light_curve(target_id)

    if lc is not None:
        lc.plot()
