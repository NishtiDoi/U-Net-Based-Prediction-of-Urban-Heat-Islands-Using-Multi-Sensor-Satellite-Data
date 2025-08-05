import ee
from data_processing.modis_data import process_modis_lst 
from data_processing.sentinel2_data import process_sentinel2
from datetime import datetime, timedelta


# Initialize Google Earth Engine
ee.Initialize(project='uhi-predict')

# Define the region of interest (Delhi)
delhi = ee.Geometry.Polygon([
    [[76.8, 28.4], [77.4, 28.4], [77.4, 28.9], [76.8, 28.9], [76.8, 28.4]]
])

# Function to export images
def export_to_drive(image):
    try:
        band_names = image.bandNames().getInfo()
        if not band_names:
            print("❌ Skipping export — image has no bands.")
            return False

        formatted_date = ee.String(image.get('formatted_date'))
        description = formatted_date.cat("_UHI_Data_Delhi")
        file_name = formatted_date.cat("_uhi_delhi")

        task = ee.batch.Export.image.toDrive(
            image=image,
            description=description.getInfo(),
            folder="GEE_Exports_1819",
            fileNamePrefix=file_name.getInfo(),
            region=delhi,
            scale=100,
            fileFormat="GeoTIFF"
        )
        task.start()
        print(f"✅ Export started for {description.getInfo()}")
        return True

    except Exception as e:
        print(f"❌ Error during export: {e}")
        return False
    

# Function to process and export daily data
def process_daily_data(date):
    # Fetch MODIS LST & AOD and Sentinel-2 NDVI, Albedo, B11, NDBI
    modis_image = process_modis_lst(delhi, date).toFloat()
    sentinel2_image = process_sentinel2(delhi, date).toFloat()

    # Merge both into a single multi-band image
    combined_image = modis_image.addBands(sentinel2_image)

    # Store formatted date as an image property
    formatted_date = date.format("YYYY-MM-dd")
    return combined_image.set('formatted_date', formatted_date)

# Function to export images from a list of dates
def export_images_from_dates(dates):
    skipped_dates = []
    for date in dates:
        ee_date = ee.Date(date)
        try:
            image = process_daily_data(ee_date)
            success = export_to_drive(image)
            if not success:
                skipped_dates.append(date)
        except Exception as e:
            print(f"❌ Skipped {date} due to error: {e}")
            skipped_dates.append(date)

    if skipped_dates:
        print("\n Skipped Dates:")
        for d in skipped_dates:
            print(" -", d)
    else:
        print("\n✅ All images exported successfully.")

# Generate daily dates (every 5 days) from Jan–Dec, 2019–2024
date_list = []
for year in range(2019, 2024):
    for month in range(1, 13):
        try:
            start_date = datetime(year, month, 1)
            if month == 12:
                next_month = datetime(year + 1, 1, 1)
            else:
                next_month = datetime(year, month + 1, 1)
            end_date = next_month - timedelta(days=1)

            while start_date <= end_date:
                date_list.append(start_date.strftime("%Y-%m-%d"))
                start_date += timedelta(days=5)
        except Exception as e:
            print(f"Skipping {year}-{month:02d} due to error: {e}")

# Trigger export
export_images_from_dates(date_list)

print("\n🚀 All daily MODIS + Sentinel-2 export tasks initiated.")




